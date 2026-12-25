# modele.py · MIA 506, journée 2 · le fichier du serveur de mon projet (étape 12), écrit dans la page du cours.

import json
import joblib
import pandas as pd

# 1. Champs obligatoires
CHAMPS = [
    "montant_fcfa",
    "solde_avant_fcfa",
    "anciennete_compte_jours",
    "nb_operations_24h",
    "nouveau_beneficiaire",
    "nouvel_appareil",
    "operation_depot",
    "operation_envoi",
    "operation_paiement_marchand",
    "operation_retrait"
]

# 2. Préparation des données
def preparer(d):
    d = d.copy()
    X = pd.DataFrame(index=d.index)

    for col in CHAMPS:
        X[col] = pd.to_numeric(d[col], errors="raise")

    return X

# 3. Chargement du modèle en production
def charger_production(chemin_registre="registre.json"):
    with open(chemin_registre, "r") as f:
        registre = json.load(f)

    production = [
        e for e in registre
        if e["stade"] == "production"
    ]

    if not production:
        raise ValueError("Aucun modèle en production dans le registre")

    entree = production[-1]
    art = joblib.load(entree["fichier"])

    return art

ART = charger_production()

# 4. Fonction de prédiction
def predire_v2(operation):

    manquants = [
        c for c in CHAMPS
        if c not in operation
    ]

    if manquants:
        return {
            "erreur": "Champs manquants : " + ", ".join(manquants),
            "version": ART["version"]
        }

    try:
        X = preparer(pd.DataFrame([operation]))

        X = X[ART["variables"]]

        modele = ART["modele"]
        seuil = ART["seuil"]

        probabilite = float(
            modele.predict_proba(X)[0][1]
        )

        prediction = int(probabilite >= seuil)

        return {
            "prediction": prediction,
            "decision": "Fraude suspectée" if prediction == 1 else "Opération normale",
            "probabilite_fraude": probabilite,
            "version": ART["version"]
        }

    except Exception as e:
        return {
            "erreur": str(e),
            "version": ART["version"]
        }

# 5. Exemple d'opération
MON_OPERATION = {
    "montant_fcfa": 5000,
    "solde_avant_fcfa": 20000,
    "anciennete_compte_jours": 180,
    "nb_operations_24h": 3,
    "nouveau_beneficiaire": 0,
    "nouvel_appareil": 0,
    "operation_depot": 0,
    "operation_envoi": 1,
    "operation_paiement_marchand": 0,
    "operation_retrait": 0
}

# 6. Tester le serveur
resultat = predire_v2(MON_OPERATION)
print("Résultat :", resultat)

# 7. Vérifications obligatoires
assert "version" in resultat, "Erreur : version absente"

test_erreur = predire_v2({})
assert "erreur" in test_erreur, "Erreur : test des champs manquants échoué"

print(" ")
print("ETAPE 12 VALIDEE")
print("Version du modèle :", ART["version"])
print("Les deux tests sont réussis.")
