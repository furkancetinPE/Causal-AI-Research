"""Sezgi: veriden nedensel grafik (DAG) taslağı çıkarmak.

Keşif sonucu bir HİPOTEZDİR. Kararsız kalan kenarları insan çözer.
"""
from dataclasses import dataclass, field

import networkx as nx
import pandas as pd
from causallearn.graph.GraphNode import GraphNode
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge


@dataclass
class KesifSonucu:
    grafik: nx.DiGraph                                   # Yönü belli kenarlar
    kararsiz: list[tuple[str, str]] = field(default_factory=list)  # Yönü bulunamayan kenarlar

    @property
    def tam_mi(self) -> bool:
        return not self.kararsiz

    def ozet(self) -> str:
        satirlar = [f"  {a} -> {b}" for a, b in self.grafik.edges]
        satirlar += [f"  {a} -- {b}   (yön belirsiz, insan karar vermeli)" for a, b in self.kararsiz]
        return "\n".join(satirlar) if satirlar else "  (kenar bulunamadı)"


def kesfet(
    df: pd.DataFrame,
    alfa: float = 0.01,
    kademeler: list[list[str]] | None = None,
    yasak: list[tuple[str, str]] | None = None,
    zorunlu: list[tuple[str, str]] | None = None,
) -> KesifSonucu:
    """PC algoritmasıyla nedensel grafik taslağı çıkarır.

    kademeler: zaman sırası. [[önce olanlar], [sonra olanlar], ...]. Sonraki
               kademe öncekine neden olamaz. En güçlü alan bilgisi budur.
    yasak / zorunlu: (neden, sonuç) çiftleri.
    """
    adlar = list(df.columns)
    dugumler = {ad: GraphNode(ad) for ad in adlar}

    bilgi = BackgroundKnowledge()
    for i, kademe in enumerate(kademeler or []):
        for ad in kademe:
            bilgi.add_node_to_tier(dugumler[ad], i)
    for a, b in yasak or []:
        bilgi.add_forbidden_by_node(dugumler[a], dugumler[b])
    for a, b in zorunlu or []:
        bilgi.add_required_by_node(dugumler[a], dugumler[b])

    cg = pc(
        df.to_numpy(dtype=float), alpha=alfa, indep_test="fisherz",
        background_knowledge=bilgi, show_progress=False, node_names=adlar,
    )
    m = cg.G.graph  # m[j,i]==1 ve m[i,j]==-1  =>  i -> j

    grafik = nx.DiGraph()
    grafik.add_nodes_from(adlar)
    kararsiz = []
    n = len(adlar)
    for i in range(n):
        for j in range(i + 1, n):
            if m[j, i] == 1 and m[i, j] == -1:
                grafik.add_edge(adlar[i], adlar[j])
            elif m[i, j] == 1 and m[j, i] == -1:
                grafik.add_edge(adlar[j], adlar[i])
            elif m[i, j] != 0 or m[j, i] != 0:
                kararsiz.append((adlar[i], adlar[j]))

    # PC zorunlu kenarı sadece yönlendirir; testler kenarı sildiyse geri koymaz.
    # Uzman bilgisi veriden üstündür: zorunluyu ekle, yasağı kaldır.
    for a, b in zorunlu or []:
        grafik.add_edge(a, b)
        kararsiz = [e for e in kararsiz if set(e) != {a, b}]
    for a, b in yasak or []:
        if grafik.has_edge(a, b):
            grafik.remove_edge(a, b)
    if not nx.is_directed_acyclic_graph(grafik):
        raise ValueError("Uzman bilgisi eklenince grafikte döngü oluştu: " + str(nx.find_cycle(grafik)))
    return KesifSonucu(grafik, kararsiz)
