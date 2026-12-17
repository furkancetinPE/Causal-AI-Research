"""DAG'ı veriyle sınamak: eksik okların iddialarını test etmek.

Her DAG, "şu iki değişken, şunlar sabitken bağımsızdır" türünden iddialar taşır
(yerel Markov özelliği: bir düğüm, ebeveynleri bilindiğinde, torunu olmayan
düğümlerden bağımsızdır). Veri bu iddialardan birini çürütürse DAG'da eksik bir
ok vardır. Tersine, testlerin geçmesi DAG'ın DOĞRU olduğunu kanıtlamaz; sadece
veriyle çelişmediğini gösterir (aynı veriyle uyumlu başka DAG'lar olabilir).

Burada doğrusal kısmi korelasyon testi kullanılıyor (hızlı, anlaşılır).
Doğrusal olmayan ilişkilerde daha güçlü testler (KCI, GCM) gerekir.
"""
from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class BagimsizlikTesti:
    x: str
    y: str
    kosul: list[str]
    kismi_korelasyon: float
    p: float

    @property
    def cigniyor(self) -> bool:  # veride iddia çiğneniyor mu?
        return self.p < 0.01 and abs(self.kismi_korelasyon) > 0.02


def _kismi_korelasyon(df: pd.DataFrame, x: str, y: str, z: list[str]) -> tuple[float, float]:
    def artik(hedef):
        if not z:
            return df[hedef].to_numpy(float) - df[hedef].mean()
        Z = np.column_stack([np.ones(len(df)), df[z].to_numpy(float)])
        b, *_ = np.linalg.lstsq(Z, df[hedef].to_numpy(float), rcond=None)
        return df[hedef].to_numpy(float) - Z @ b
    rx, ry = artik(x), artik(y)
    r, _ = stats.pearsonr(rx, ry)
    n, k = len(df), len(z)
    t = r * np.sqrt((n - k - 2) / max(1 - r * r, 1e-12))
    p = 2 * stats.t.sf(abs(t), n - k - 2)
    return float(r), float(p)


def dag_test_et(df: pd.DataFrame, grafik: nx.DiGraph) -> list[BagimsizlikTesti]:
    """DAG'ın yerel Markov iddialarının her birini veride test eder."""
    sonuc = []
    dugumler = list(grafik.nodes)
    for v in dugumler:
        ebeveyn = sorted(grafik.predecessors(v))
        torun = nx.descendants(grafik, v)
        for u in dugumler:
            if u == v or u in ebeveyn or u in torun:
                continue
            r, p = _kismi_korelasyon(df, v, u, ebeveyn)
            sonuc.append(BagimsizlikTesti(v, u, ebeveyn, r, p))
    return sonuc
