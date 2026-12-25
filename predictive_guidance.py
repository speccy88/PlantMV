# ruff: noqa: RUF001
"""Route predictive work by the user's measurement and decision objective."""

from plantmv_ui import st

OBJECTIVES = {
    "predictive": "Estimer une mesure actuelle · Capteur logiciel",
    "forecast": "Prévoir une valeur future · Prévision chronologique",
    "energy": "Créer un modèle énergétique",
    "maintenance": "Suivre l’efficacité ou un écart de fonctionnement",
}


def choose_prediction_goal() -> str:
    goal = st.radio(
        "Quel est votre objectif ?",
        list(OBJECTIVES),
        format_func=OBJECTIVES.get,
        key="prediction_goal",
    )
    if goal == "predictive":
        st.write(
            "Un capteur logiciel estime une mesure de laboratoire ou de procédé à partir "
            "des capteurs disponibles au même instant. Il faut des exemples de la cible mesurée."
        )
        st.markdown(
            "- **OLS** donne une équation linéaire directement interprétable. **Ridge** stabilise "
            "ses coefficients lorsque plusieurs capteurs varient ensemble.\n"
            "- **PLS (PSL)** résume les entrées corrélées en composantes liées à la cible. "
            "Les coefficients normalisés indiquent le sens de l’effet ajusté et l’IVP mesure "
            "l’importance de chaque entrée dans la projection.\n"
            "- **XGBoost** et le **réseau neuronal** modélisent les relations non linéaires. "
            "Dans **Comparer les modèles**, comparez la MAE, la RMSE et le biais sur les mêmes "
            "dates de validation pour juger du gain.\n"
            "- **Kumo Tabular** estime une cible numérique à partir d’exemples historiques. "
            "Choisissez **Évaluer Kumo Tabular** pour comparer le modèle préentraîné à la "
            "moyenne des exemples sur des observations ultérieures."
        )
    elif goal == "forecast":
        st.write(
            "Choisissez l’horizon auquel la valeur sera nécessaire. La persistance reprend "
            "la dernière mesure connue. Une référence saisonnière reprend le même moment du "
            "cycle. Une régression sur retards permet de tester l’apport des capteurs passés. "
            "Un GRU apprend les dépendances temporelles sur votre historique. Chronos et Granite "
            "peuvent démarrer avec des poids préentraînés. Vérifiez le gain de ces modèles et de "
            "leur ajustement local à chaque horizon, aux mêmes dates et avec les informations "
            "disponibles au départ."
        )
    elif goal == "energy":
        st.write(
            "Une référence énergétique estime la consommation attendue compte tenu de la "
            "production et des conditions d’exploitation. L’espace Analyse énergétique guide "
            "la préparation des périodes et l’examen des écarts. OLS fournit une équation par "
            "facteur. PLS peut être utile si production, débit et charge sont très corrélés. "
            "Comparez-les sur les mêmes périodes complètes."
        )
    else:
        st.write(
            "Une référence de fonctionnement sain estime la valeur attendue à charge comparable. "
            "Un résidu persistant peut signaler une perte d’efficacité. Comparez Ridge à une "
            "référence de persistance et vérifiez les écarts sur une période distincte. "
            "Pour suivre une consommation d’énergie ajustée à la production, choisissez "
            "Créer un modèle énergétique."
        )
    return goal
