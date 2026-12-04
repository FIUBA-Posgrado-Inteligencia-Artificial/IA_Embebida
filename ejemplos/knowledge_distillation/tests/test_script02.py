"""Tests de script02.py (KD en CIFAR-100). Corren en CPU, sin bajar CIFAR-100.

Uso:
    cd examples/knowledge_distillation
    uv run --with pytest python -m pytest tests -q
"""

import json

import pytest
import torch

import script02
from script02 import MODELOS, VARIANTES, aumentar, entrenar, faltantes, juntar, subconjunto


@pytest.mark.parametrize("nombre, params", [
    ("resnet18", 11_220_132),
    ("resnet20", 278_324),
    ("resnet8", 83_892),
    ("cnn_32_64_128", 106_372),
    ("cnn_16_32_64", 30_196),
])
def test_parametros_de_los_modelos(nombre, params):
    m = MODELOS[nombre]()
    assert sum(p.numel() for p in m.parameters()) == params
    assert m.eval()(torch.randn(2, 3, 32, 32)).shape == (2, 100)


def test_variantes():
    assert VARIANTES == {
        "ce_todos": {"pocos": False, "T": None, "alpha": None},
        "ce_pocos": {"pocos": True, "T": None, "alpha": None},
        "kd_pocos": {"pocos": True, "T": 4.0, "alpha": 0.9},
        "kd_todos_t4": {"pocos": False, "T": 4.0, "alpha": 0.9},
        "kd_todos_t2": {"pocos": False, "T": 2.0, "alpha": 0.5},
    }


def test_subconjunto_estratificado():
    y = torch.arange(100).repeat(30)
    sub = subconjunto(y, 1000)
    assert len(sub) == 1000 and len(set(sub.tolist())) == 1000
    assert torch.bincount(y[sub], minlength=100).tolist() == [10] * 100
    assert torch.equal(sub, subconjunto(y, 1000))


def test_aumentar_sin_padding_es_identidad_o_espejo():
    x = torch.randn(16, 3, 32, 32)
    out = aumentar(x, torch.Generator().manual_seed(0), pad=0)
    assert out.shape == x.shape
    for a, b in zip(x, out):
        assert torch.equal(a, b) or torch.equal(a.flip(2), b)


@pytest.mark.parametrize("con_profesor", [False, True])
def test_entrenar_ce_y_kd_en_cpu(con_profesor):
    torch.manual_seed(0)
    X, y = torch.randn(16, 3, 32, 32), torch.arange(16) % 100
    profesor = MODELOS["cnn_16_32_64"]().eval().requires_grad_(False) if con_profesor else None
    curva = entrenar(MODELOS["cnn_16_32_64"](), X, y, X, y, pasos=2, semilla=0, lr=0.01, batch=8,
                     profesor=profesor, n_eval=2)
    assert [p for p, _ in curva] == [1, 2]
    assert all(0.0 <= a <= 1.0 for _, a in curva)


def _corrida(d, alumno, variante, semilla, acc):
    f = d / alumno / f"{variante}_s{semilla}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"alumno": alumno, "variante": variante, "semilla": semilla, "params": 10,
                             "macs": 20, "acc": acc, "curva": [[1, acc]], "tiempo_s": 1.0}))


def test_juntar_y_faltantes(tmp_path, monkeypatch):
    monkeypatch.setattr(script02, "ALUMNOS", ["resnet8"])
    monkeypatch.setattr(script02, "SEMILLAS", [0, 1])
    (tmp_path / "profesor.json").write_text(json.dumps({"params": 1, "macs": 2, "acc": 0.78, "curva": [],
                                                        "tiempo_s": 3.0}))
    for v in VARIANTES:
        _corrida(tmp_path, "resnet8", v, 1, 0.6)
        if v != "kd_pocos":
            _corrida(tmp_path, "resnet8", v, 0, 0.5)

    assert faltantes(tmp_path) == ["resnet8 kd_pocos s0"]

    r = juntar(tmp_path)
    assert r["profesor"]["acc"] == 0.78
    assert r["alumnos"]["resnet8"]["params"] == 10
    assert r["alumnos"]["resnet8"]["variantes"]["ce_todos"]["acc"] == [0.5, 0.6]
    assert r["alumnos"]["resnet8"]["variantes"]["kd_pocos"]["acc"] == [0.6]
    assert r["config"]["semillas"] == [0, 1]
