"""Selection rules that run the code published by their authors, without a change in their files.

get_rival_code.sh downloads the versions below into rival_code/. Only the graphics card, the data loader
and the network are replaced here, so that the rules read the same vectors and classifier as all others.

    PCoreSet (also class-balanced)  erjui/PCoreSet                  e3216c6
    BADGE                           JordanAsh/badge                 a2d18ac
    TypiClust                       avihu111/TypiClust              4097a71
    CLUE (T = 1 and T = 0.1)        virajprabhu/CLUE                87009d5
    ActiveFT                        yichen928/ActiveFT              0687b00
    DropQuery                       sanketx/AL-foundation-models    aa015d2
    Uncertainty Herding             BorealisAI/uherding             75299cd
"""
import ast
import contextlib
import importlib.util
import io
import os
import random
import sys
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import euclidean_distances

from .common import log_softmax

ROOT = os.environ.get("RIVAL_CODE", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rival_code"))
torch.set_num_threads(1)
torch.Tensor.cuda = lambda self, *a, **k: self
nn.Module.cuda = lambda self, *a, **k: self


# ---------------------------------------------------------------- loading of the authors' files
def _module(name, **content):
    m = types.ModuleType(name)
    m.__dict__.update(content)
    sys.modules[name] = m
    return m


def _load(name, *path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, *path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _only(path, names, env):
    """Run only the named functions and classes of a file; their text is not changed."""
    full = os.path.join(ROOT, *path)
    with open(full) as handle:
        tree = ast.parse(handle.read())
    tree.body = [part for part in tree.body if getattr(part, "name", None) in names]
    exec(compile(tree, full, "exec"), env)
    return env


class _FlatIndex:
    """Exact nearest neighbours in place of faiss."""

    def __init__(self, d):
        self.x = None

    def add(self, x):
        self.x = x

    def search(self, q, k):
        d = ((q[:, None] - self.x[None]) ** 2).sum(-1)
        i = np.argsort(d, 1, kind="stable")[:, :k]
        return np.take_along_axis(d, i, 1), i


class _Kmeans:
    def __init__(self, d, k, **options):
        self.k = k

    def train(self, x, weights=None, init_centroids=None):
        self.c = KMeans(self.k, init=init_centroids, n_init=1, max_iter=100).fit(x, sample_weight=weights).cluster_centers_
        self.index = self

    def search(self, q, k):
        d = ((q[:, None] - self.c[None]) ** 2).sum(-1)
        i = d.argmin(1)
        return d.min(1)[:, None].astype(np.float32), i[:, None]


_module("faiss", IndexFlatL2=_FlatIndex, index_cpu_to_all_gpus=lambda i: i, Kmeans=_Kmeans)
for _name in ("pycls", "pycls.datasets", "pycls.utils", "rich", "ALFM", "ALFM.src", "ALFM.src.clustering",
              "ALFM.src.query_strategies", "ALFM.src.classifiers", "ALFM.src.init_strategies"):
    _module(_name)
_module("rich.progress", track=lambda x, **k: x)
_vectors = _module("pycls.datasets.utils", load_features=lambda name, seed: _vectors.x)
sys.modules["pycls.datasets"].utils = _vectors
sys.modules["pycls"].datasets = sys.modules["pycls.datasets"]
_module("pycls.utils.io", compute_cand_size=None)
_module("ALFM.src.classifiers.classifier_wrapper", ClassifierWrapper=object)
_module("ALFM.src.init_strategies.base_init", BaseInit=object)

_pcoreset = _load("pcoreset_strategies", "PCoreSet", "strategies.py")
_pcoreset.tqdm = lambda x, **k: x
_Badge = _only(("badge", "query_strategies", "badge_sampling.py"), {"distance", "init_centers", "BadgeSampling"},
               dict(np=np, stats=stats, Strategy=object))["BadgeSampling"]
_typiclust = _load("typiclust", "TypiClust", "deep-al", "pycls", "al", "typiclust.py")
_clue_tools = types.SimpleNamespace()
_clue_torch = types.SimpleNamespace(log=torch.log, utils=types.SimpleNamespace(data=types.SimpleNamespace(DataLoader=lambda *a, **k: None)))
_Clue = _only(("CLUE", "sample.py"), {"SamplingStrategy", "CLUESampling"},
              dict(np=np, nn=nn, torch=_clue_torch, KMeans=KMeans, euclidean_distances=euclidean_distances, utils=_clue_tools,
                   register_strategy=lambda name: (lambda c: c), ActualSequentialSampler=lambda x: x, pdb=None, copy=None, F=F))["CLUESampling"]
_load("utils", "ActiveFT", "data_selection", "sample_tools", "utils.py")
_activeft = _load("activeft", "ActiveFT", "data_selection", "sample_tools", "ActiveFT_CIFAR.py")
torch.autograd.set_detect_anomaly(False)
_load("ALFM.src.clustering.kmeans", "AL-foundation-models", "ALFM", "src", "clustering", "kmeans.py")
_load("ALFM.src.query_strategies.base_query", "AL-foundation-models", "ALFM", "src", "query_strategies", "base_query.py")
_dropquery = _load("dropquery", "AL-foundation-models", "ALFM", "src", "query_strategies", "dropout.py")
_herding = _load("herding", "uherding", "deep-al", "pycls", "al", "uherding.py")


# ---------------------------------------------------------------- one call for all rules
def _logits(model, x):
    return x @ model.coef_.T + model.intercept_


def _log(p):
    return torch.tensor(np.log(np.asarray(p, float) + 1e-12))


def _seed(rng):
    seed = int(rng.integers(2**31 - 1))
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    return seed


def pcoreset(state, b, rng, strategy="pcoreset", p_pool=None, p_known=None, teacher=None):
    _seed(rng)
    x, pool, known = state.data.x, state.pool, state.known
    teacher = state.evidence.teacher if teacher is None else teacher
    p_pool = state.model.predict_proba(x[pool]) if p_pool is None else p_pool
    p_known = state.model.predict_proba(x[known]) if p_known is None else p_known
    n = len(pool)
    unnamed = [dict(indices=torch.arange(n), features=torch.tensor(x[pool]), ce_out=_log(p_pool), kd_out=_log(teacher[pool]),
                    teacher_logits=_log(teacher[pool]), labels=torch.zeros(n))]

    class Student(nn.Module):
        def forward(self, i):
            i = i.numpy()
            return _log(p_known[i]), _log(teacher[known][i]), torch.tensor(x[known][i])

    with contextlib.redirect_stdout(io.StringIO()):
        chosen = _pcoreset.select_queries(types.SimpleNamespace(active_learning_queries=b), unnamed, strategy,
                                          support_loader=[(torch.arange(len(known)), torch.tensor(state.data.y[known]))],
                                          student_normalize=lambda v: v, student_model=Student())
    return np.asarray(chosen)[:b].astype(int)


def pcoreset_balanced(state, b, rng, **k):
    return pcoreset(state, b, rng, strategy="classbalanced", **k)


def badge(state, b, rng):
    _seed(rng)
    u = state.data.x[state.pool]
    p, n = state.model.predict_proba(u), len(u)
    rule = object.__new__(_Badge)
    rule.n_pool, rule.idxs_lb, rule.X, rule.Y = n, np.zeros(n, bool), np.arange(n), torch.zeros(n)
    rule.get_embedding = lambda *a, **k: (torch.tensor(u.astype(np.float64)), torch.tensor(p.astype(np.float64)))
    with contextlib.redirect_stdout(io.StringIO()):
        return np.asarray(rule.query(b))


def typiclust(state, b, rng):
    seed = _seed(rng)
    known, u = state.data.x[state.known], state.data.x[state.pool]
    _vectors.x = np.concatenate([known, u]).astype(np.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        rule = _typiclust.TypiClust({"DATASET": {"NAME": "x"}, "RNG_SEED": seed}, np.arange(len(known)),
                                    np.arange(len(known), len(known) + len(u)), b)
        rule.clusters = np.unique(rule.clusters, return_inverse=True)[1]
        return np.asarray(rule.select_samples()[0]) - len(known)


def clue(state, b, rng, temperature=1.0):
    _seed(rng)
    u = state.data.x[state.pool]
    p, n = state.model.predict_proba(u), len(u)
    rule = object.__new__(_Clue)
    rule.train_idx, rule.idxs_lb, rule.T, rule.num_classes = np.arange(n), np.zeros(n, bool), temperature, p.shape[1]
    rule.args = types.SimpleNamespace(cnn="ResNet34", batch_size=1)
    rule.model, rule.dset, rule.device = types.SimpleNamespace(eval=lambda: None), None, None
    _clue_tools.get_embedding = lambda *a, **k: (_log(p), None, None, torch.tensor(u))
    with contextlib.redirect_stdout(io.StringIO()):
        return np.asarray(rule.query(b))


def clue_01(state, b, rng):
    return clue(state, b, rng, temperature=0.1)


def activeft(state, b, rng):
    _seed(rng)
    options = types.SimpleNamespace(temperature=0.07, init="random", distance="euclidean", balance=1.0, lr=0.001, scheduler="none", max_iter=300)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return np.asarray(_activeft.optimize_dist(torch.tensor(state.data.x[state.pool].astype(np.float32)), b, options))


class _Network:
    def __init__(self, model):
        self.model = model

    def get_probs(self, x, dropout=False):
        x = F.dropout(torch.tensor(x), 0.75, training=dropout)
        return torch.softmax(torch.tensor(_logits(self.model, x.numpy())), 1)

    def get_probs_and_embedding(self, x):
        return self.get_probs(x), torch.tensor(x)


def dropquery(state, b, rng):
    _seed(rng)
    u = state.data.x[state.pool].astype(np.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        rule = _dropquery.Dropout(num_iter=3, features=u, labels=None, init_sampler=None)
        rule.update_state(1, np.zeros(len(u), bool), _Network(state.model))
        return np.flatnonzero(rule.query(b))


def _temperature(state, rng):
    """Temperature of the classifier, fitted on 30 % of the named photos."""
    x, y, known = state.data.x, state.data.y, state.known
    order = rng.permutation(len(known))
    held = order[: max(5, int(0.3 * len(known)))]
    rest = np.setdiff1d(order, held)
    z = _logits(state.train(known[rest]), x[known[held]])
    loss = lambda a: -log_softmax(z / np.exp(a))[np.arange(len(held)), y[known[held]]].mean()
    return float(np.exp(minimize_scalar(loss, bounds=(-3, 3), method="bounded").x))


def uncertainty_herding(state, b, rng):
    _seed(rng)
    x = state.data.x.astype(np.float32)
    temperature = _temperature(state, rng)
    a = torch.tensor(np.r_[x[state.known], x[state.pool]])
    a = a / a.norm(dim=1, keepdim=True)
    known, total, vectors = len(state.known), len(a), a.numpy()
    rule = object.__new__(_herding.UHerding)
    rule.device, rule.budgetSize, rule.unc_measure = "cpu", b, "margin"
    rule.lSet, rule.total_uSet, rule.relevant_indices = np.arange(known), np.arange(known, total), np.arange(total)
    near = torch.tril(_herding.compute_norm(a[:known], a[:known], "cpu"), diagonal=-1)
    rule.delta = near[near > 0].min().item()
    rule.kernel_all = _herding.RBFKernel("cpu").compute_kernel(a, a, rule.delta)
    rule.kernel_la = rule.kernel_all[:known]
    rule.cfg = types.SimpleNamespace(ACTIVE_LEARNING=types.SimpleNamespace(TEMP=temperature))
    rule.dataset = rule.uncertainty_path = rule.indices_path = rule.logit_path = None
    rule.save_results = lambda *a: None

    class Loader(list):
        dataset = types.SimpleNamespace(no_aug=False)

    class Model:
        def to(self, device):
            return self

        def __call__(self, i, y):
            return {"preds": torch.tensor(_logits(state.model, vectors[i.numpy()]))}

    rule.dataObj = types.SimpleNamespace(getSequentialDataLoader=lambda **k: Loader([(torch.arange(total), torch.zeros(total))]))
    rule.clf_model = Model()
    with contextlib.redirect_stdout(io.StringIO()):
        return np.asarray(rule.select_samples()[0]) - known
