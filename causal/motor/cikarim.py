"""Ön beyin: verilen DAG ile tedavinin sonuca etkisini hesaplamak (DoWhy)."""
from dataclasses import dataclass

import networkx as nx
import pandas as pd
from dowhy import CausalModel


@dataclass
class CikarimSonucu:
    etki: float
    guven_araligi: tuple[float, float] | None
    yontem: str
    kontrol_edilenler: list[str]
    model: CausalModel
    tahmin: object  # dowhy CausalEstimate
    tanim: object   # dowhy IdentifiedEstimand


def etki_tahmin_et(
    df: pd.DataFrame,
    grafik: nx.DiGraph,
    tedavi: str,
    sonuc: str,
    yontem: str = "backdoor.linear_regression",
    bootstrap: int = 100,
) -> CikarimSonucu:
    """DoWhy'ın dört adımından ilk üçü: modelle, tanımla, tahmin et.

    yontem örnekleri: backdoor.linear_regression, backdoor.propensity_score_matching,
    backdoor.propensity_score_weighting, backdoor.econml.dml.LinearDML
    """
    model = CausalModel(data=df, treatment=tedavi, outcome=sonuc, graph=grafik)
    tanim = model.identify_effect(proceed_when_unidentifiable=False)

    # bootstrap: güven aralığı için kaç kez yeniden örnekleneceği (0 = aralık hesaplama).
    init = {"num_simulations": bootstrap} if bootstrap else {}
    if "econml" in yontem:
        from sklearn.ensemble import GradientBoostingRegressor
        init = {"model_y": GradientBoostingRegressor(), "model_t": GradientBoostingRegressor()}
    tahmin = model.estimate_effect(
        tanim, method_name=yontem, confidence_intervals=bool(bootstrap),
        method_params={"init_params": init, "fit_params": {}})

    ga = None
    try:
        if not bootstrap:
            raise ValueError
        alt, ust = tahmin.get_confidence_intervals()
        ga = (float(alt), float(ust))
    except Exception:
        pass

    kontrol = list(tanim.get_backdoor_variables() or [])
    return CikarimSonucu(float(tahmin.value), ga, yontem, kontrol, model, tahmin, tanim)
