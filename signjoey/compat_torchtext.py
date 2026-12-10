# coding: utf-8
"""
compat_torchtext — substituto mínimo do `torchtext` 0.5 (API "legacy") para o SLT.

POR QUE ESTE ARQUIVO EXISTE
---------------------------
O repositório original (neccam/slt, Camgoz et al., CVPR 2020) depende de
`torchtext==0.5.0`, cuja API (Field, Example, Dataset, BucketIterator, Batch)
foi removida das versões recentes e não é compatível com o PyTorch 2.x
exigido pelas GPUs NVIDIA Blackwell (compute capability 12.0, CUDA >= 12.8).

Este módulo reimplementa APENAS as partes dessa API usadas pelo SLT,
reproduzindo o comportamento do torchtext 0.5:
  - Field.preprocess / pad / numericalize (inclusive o dtype dos comprimentos);
  - Example.fromlist;
  - Dataset (filter_pred, acesso por atributo, split);
  - interleave_keys;
  - Iterator / BucketIterator com o mesmo agrupamento em "pools" de
    100 x batch_size, ordenação dentro do lote e embaralhamento com estado
    aleatório próprio (RandomShuffler), como no original;
  - Batch.

É uma ADAPTAÇÃO DE ENGENHARIA: não altera modelo, losses nem treinamento.
Referência do comportamento: código-fonte do torchtext 0.5.0
(torchtext/data/{field,example,dataset,iterator,batch,utils}.py).

Uso: trocar `from torchtext import data` por
     `from signjoey import compat_torchtext as data`
e `from torchtext.data import X` por `from signjoey.compat_torchtext import X`.
"""
from __future__ import annotations

import math
import random
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterable, Iterator as TIterator, List, Optional, Sequence, Tuple

import torch

__all__ = [
    "RawField",
    "Field",
    "Example",
    "Dataset",
    "Iterator",
    "BucketIterator",
    "Batch",
    "interleave_keys",
    "batch",
    "pool",
]


# --------------------------------------------------------------------------- #
# utils (torchtext/data/utils.py e iterator.py)
# --------------------------------------------------------------------------- #
def interleave_keys(a: int, b: int) -> int:
    """Intercala os bits de a e b (chave de ordenação conjunta, como no torchtext)."""

    def interleave(args):
        return "".join([x for t in zip(*args) for x in t])

    return int("".join(interleave(format(x, "016b") for x in (a, b))), base=2)


class RandomShuffler:
    """Embaralhador com estado aleatório próprio (igual ao torchtext 0.5)."""

    def __init__(self, random_state=None):
        self._random_state = random_state
        if self._random_state is None:
            self._random_state = random.getstate()

    @contextmanager
    def use_internal_state(self):
        old_state = random.getstate()
        random.setstate(self._random_state)
        yield
        self._random_state = random.getstate()
        random.setstate(old_state)

    @property
    def random_state(self):
        return self._random_state

    @random_state.setter
    def random_state(self, s):
        self._random_state = s

    def __call__(self, data):
        with self.use_internal_state():
            return random.sample(data, len(data))


def batch(data: Iterable, batch_size: int, batch_size_fn: Optional[Callable] = None):
    """Agrupa os exemplos em lotes (torchtext.data.iterator.batch)."""
    if batch_size_fn is None:

        def batch_size_fn(new, count, sofar):  # noqa: ARG001
            return count

    minibatch, size_so_far = [], 0
    for ex in data:
        minibatch.append(ex)
        size_so_far = batch_size_fn(ex, len(minibatch), size_so_far)
        if size_so_far == batch_size:
            yield minibatch
            minibatch, size_so_far = [], 0
        elif size_so_far > batch_size:
            yield minibatch[:-1]
            minibatch, size_so_far = minibatch[-1:], batch_size_fn(ex, 1, 0)
    if minibatch:
        yield minibatch


def pool(
    data: Iterable,
    batch_size: int,
    key: Callable,
    batch_size_fn: Optional[Callable] = None,
    random_shuffler: Optional[Callable] = None,
    shuffle: bool = False,
    sort_within_batch: bool = False,
):
    """Ordena em blocos de 100 x batch_size, forma lotes e embaralha os lotes
    (torchtext.data.iterator.pool)."""
    if random_shuffler is None:
        random_shuffler = random.shuffle
    for p in batch(data, batch_size * 100, batch_size_fn):
        p_batch = (
            batch(sorted(p, key=key), batch_size, batch_size_fn)
            if sort_within_batch
            else batch(p, batch_size, batch_size_fn)
        )
        if shuffle:
            for b in random_shuffler(list(p_batch)):
                yield b
        else:
            for b in list(p_batch):
                yield b


# --------------------------------------------------------------------------- #
# Fields (torchtext/data/field.py)
# --------------------------------------------------------------------------- #
class RawField:
    """Campo sem processamento (ex.: nome da sequência, sinalizante)."""

    def __init__(self, preprocessing: Optional[Callable] = None,
                 postprocessing: Optional[Callable] = None, is_target: bool = False):
        self.preprocessing = preprocessing
        self.postprocessing = postprocessing
        self.is_target = is_target

    def preprocess(self, x: Any) -> Any:
        return self.preprocessing(x) if self.preprocessing is not None else x

    def process(self, batch: List[Any], *args, **kwargs) -> Any:
        if self.postprocessing is not None:
            batch = self.postprocessing(batch)
        return batch


class Field(RawField):
    """Campo sequencial com tokenização, padding e numericalização."""

    def __init__(
        self,
        sequential: bool = True,
        use_vocab: bool = True,
        init_token: Optional[Any] = None,
        eos_token: Optional[Any] = None,
        fix_length: Optional[int] = None,
        dtype: torch.dtype = torch.long,
        preprocessing: Optional[Callable] = None,
        postprocessing: Optional[Callable] = None,
        lower: bool = False,
        tokenize: Optional[Callable] = None,
        include_lengths: bool = False,
        batch_first: bool = False,
        pad_token: Any = "<pad>",
        unk_token: Any = "<unk>",
        pad_first: bool = False,
        truncate_first: bool = False,
        is_target: bool = False,
    ):
        super().__init__(preprocessing=preprocessing, postprocessing=postprocessing,
                         is_target=is_target)
        self.sequential = sequential
        self.use_vocab = use_vocab
        self.init_token = init_token
        self.eos_token = eos_token
        self.unk_token = unk_token
        self.fix_length = fix_length
        self.dtype = dtype
        self.lower = lower
        # torchtext 0.5: tokenize=None -> str.split
        self.tokenize = tokenize if tokenize is not None else str.split
        self.include_lengths = include_lengths
        self.batch_first = batch_first
        self.pad_token = pad_token if sequential else None
        self.pad_first = pad_first
        self.truncate_first = truncate_first
        self.vocab = None  # atribuído externamente (data.py faz field.vocab = ...)

    def preprocess(self, x: Any) -> Any:
        if self.sequential and isinstance(x, str):
            x = self.tokenize(x.rstrip("\n"))
        if self.lower:
            # Pipeline(str.lower): aplica token a token em listas
            x = [t.lower() for t in x] if isinstance(x, list) else x.lower()
        if self.preprocessing is not None:
            return self.preprocessing(x)
        return x

    def process(self, batch: List[Any], device: Optional[torch.device] = None):
        padded = self.pad(batch)
        return self.numericalize(padded, device=device)

    def pad(self, minibatch: Sequence[Any]):
        minibatch = list(minibatch)
        if not self.sequential:
            return minibatch
        if self.fix_length is None:
            max_len = max(len(x) for x in minibatch)
        else:
            max_len = self.fix_length + (self.init_token, self.eos_token).count(None) - 2
        padded, lengths = [], []
        for x in minibatch:
            body = list(x[-max_len:] if self.truncate_first else x[:max_len])
            n_pad = max(0, max_len - len(x))
            if self.pad_first:
                padded.append(
                    [self.pad_token] * n_pad
                    + ([] if self.init_token is None else [self.init_token])
                    + body
                    + ([] if self.eos_token is None else [self.eos_token])
                )
            else:
                padded.append(
                    ([] if self.init_token is None else [self.init_token])
                    + body
                    + ([] if self.eos_token is None else [self.eos_token])
                    + [self.pad_token] * n_pad
                )
            lengths.append(len(padded[-1]) - n_pad)
        if self.include_lengths:
            return padded, lengths
        return padded

    def numericalize(self, arr, device: Optional[torch.device] = None):
        if self.include_lengths and not isinstance(arr, tuple):
            raise ValueError("Field has include_lengths set to True, but input data "
                             "is not a tuple of (data batch, batch lengths).")
        lengths = None
        if isinstance(arr, tuple):
            arr, lengths = arr
            # torchtext 0.5: comprimentos com o MESMO dtype do campo
            lengths = torch.tensor(lengths, dtype=self.dtype, device=device)

        if self.use_vocab:
            if self.vocab is None:
                raise RuntimeError("Field.vocab não foi definido antes da numericalização.")
            if self.sequential:
                arr = [[self.vocab.stoi[x] for x in ex] for ex in arr]
            else:
                arr = [self.vocab.stoi[x] for x in arr]
            if self.postprocessing is not None:
                arr = self.postprocessing(arr, self.vocab)
        else:
            if self.postprocessing is not None:
                arr = self.postprocessing(arr, None)

        if isinstance(arr, torch.Tensor):
            # equivale a torch.tensor(arr) do original, sem o aviso de cópia
            var = arr.detach().clone().to(dtype=self.dtype, device=device)
        else:
            var = torch.tensor(arr, dtype=self.dtype, device=device)

        if self.sequential and not self.batch_first:
            var.t_()
        if self.sequential:
            var = var.contiguous()
        if self.include_lengths:
            return var, lengths
        return var


# --------------------------------------------------------------------------- #
# Example / Dataset (torchtext/data/example.py, dataset.py)
# --------------------------------------------------------------------------- #
class Example:
    """Um exemplo: atributos preenchidos pelo preprocess de cada campo."""

    @classmethod
    def fromlist(cls, data: Sequence[Any], fields: Sequence[Tuple[str, Any]]) -> "Example":
        ex = cls()
        for (name, field), val in zip(fields, data):
            if field is not None:
                if isinstance(val, str):
                    val = val.rstrip("\n")
                if isinstance(name, tuple):
                    for n, f in zip(name, field):
                        setattr(ex, n, f.preprocess(val))
                else:
                    setattr(ex, name, field.preprocess(val))
        return ex


class Dataset:
    """Conjunto de Examples com campos associados."""

    sort_key: Optional[Callable] = None

    def __init__(self, examples: Iterable[Example], fields: Sequence[Tuple[str, Any]],
                 filter_pred: Optional[Callable[[Example], bool]] = None):
        if filter_pred is not None:
            examples = [ex for ex in examples if filter_pred(ex)]
        self.examples: List[Example] = list(examples)
        self.fields: Dict[str, Any] = dict(fields)
        for n, f in list(self.fields.items()):
            if isinstance(n, tuple):
                self.fields.update(zip(n, f))
                del self.fields[n]

    def __getitem__(self, i: int) -> Example:
        return self.examples[i]

    def __len__(self) -> int:
        return len(self.examples)

    def __iter__(self) -> TIterator[Example]:
        yield from self.examples

    def __getattr__(self, attr: str):
        # Ex.: dataset.sequence / dataset.gls -> gerador com o atributo de cada exemplo
        if attr in ("examples", "fields"):
            raise AttributeError(attr)
        if attr in self.fields:
            return (getattr(x, attr) for x in self.examples)
        raise AttributeError(attr)

    def split(self, split_ratio=0.7, stratified=False, strata_field="label", random_state=None):
        """Divisão aleatória simples (usada apenas por random_*_subset; o SLT usa -1 por padrão).

        Observação: reimplementação simplificada; não reproduz bit a bit a
        divisão do torchtext. Não é usada na configuração original (sign.yaml).
        """
        if stratified:
            raise NotImplementedError("split estratificado não implementado no compat.")
        if isinstance(split_ratio, float):
            ratios = [split_ratio, 1 - split_ratio]
        else:
            ratios = list(split_ratio)
        rnd = random.Random()
        if random_state is not None:
            rnd.setstate(random_state)
        idx = list(range(len(self.examples)))
        rnd.shuffle(idx)
        n_first = int(round(ratios[0] * len(idx)))
        parts = [idx[:n_first], idx[n_first:]]
        out = []
        for p in parts:
            ds = Dataset([self.examples[i] for i in p], list(self.fields.items()))
            ds.sort_key = self.sort_key
            out.append(ds)
        return tuple(out)


# --------------------------------------------------------------------------- #
# Batch / Iterators (torchtext/data/batch.py, iterator.py)
# --------------------------------------------------------------------------- #
class Batch:
    """Lote: cada campo do dataset vira um atributo já processado."""

    def __init__(self, data: Optional[List[Example]] = None, dataset: Optional[Dataset] = None,
                 device: Optional[torch.device] = None):
        if data is not None:
            self.batch_size = len(data)
            self.dataset = dataset
            self.fields = dataset.fields.keys()
            for name, field in dataset.fields.items():
                if field is not None:
                    values = [getattr(x, name) for x in data]
                    setattr(self, name, field.process(values, device=device))

    def __len__(self) -> int:
        return self.batch_size


class Iterator:
    """Iterador de lotes com a mesma semântica do torchtext 0.5."""

    def __init__(self, dataset: Dataset, batch_size: int, sort_key: Optional[Callable] = None,
                 device: Optional[torch.device] = None, batch_size_fn: Optional[Callable] = None,
                 train: bool = True, repeat: bool = False, shuffle: Optional[bool] = None,
                 sort: Optional[bool] = None, sort_within_batch: Optional[bool] = None):
        self.batch_size, self.train, self.dataset = batch_size, train, dataset
        self.batch_size_fn = batch_size_fn
        self.iterations = 0
        self.repeat = repeat
        self.shuffle = train if shuffle is None else shuffle
        self.sort = (not train) if sort is None else sort
        self.sort_within_batch = self.sort if sort_within_batch is None else sort_within_batch
        self.sort_key = dataset.sort_key if sort_key is None else sort_key
        self.device = device
        self.random_shuffler = RandomShuffler()
        self._iterations_this_epoch = 0
        self._random_state_this_epoch = None
        self.batches: Iterable[List[Example]] = []

    def data(self) -> List[Example]:
        if self.sort:
            return sorted(self.dataset, key=self.sort_key)
        if self.shuffle:
            return [self.dataset[i] for i in self.random_shuffler(range(len(self.dataset)))]
        return list(self.dataset)

    def init_epoch(self) -> None:
        self._random_state_this_epoch = self.random_shuffler.random_state
        self.create_batches()
        self._iterations_this_epoch = 0
        if not self.repeat:
            self.iterations = 0

    def create_batches(self) -> None:
        self.batches = batch(self.data(), self.batch_size, self.batch_size_fn)

    @property
    def epoch(self) -> float:
        return math.floor(self.iterations / len(self))

    def __len__(self) -> int:
        if self.batch_size_fn is not None:
            raise NotImplementedError
        return math.ceil(len(self.dataset) / self.batch_size)

    def __iter__(self):
        while True:
            self.init_epoch()
            for idx, minibatch in enumerate(self.batches):
                if self._iterations_this_epoch > idx:
                    continue
                self.iterations += 1
                self._iterations_this_epoch += 1
                if self.sort_within_batch:
                    if self.sort:
                        minibatch.reverse()
                    else:
                        minibatch.sort(key=self.sort_key, reverse=True)
                yield Batch(minibatch, self.dataset, self.device)
            if not self.repeat:
                return


class BucketIterator(Iterator):
    """Agrupa exemplos de comprimento parecido (pool) para reduzir padding."""

    def create_batches(self) -> None:
        if self.sort:
            self.batches = batch(self.data(), self.batch_size, self.batch_size_fn)
        else:
            self.batches = pool(
                self.data(),
                self.batch_size,
                self.sort_key,
                self.batch_size_fn,
                random_shuffler=self.random_shuffler,
                shuffle=self.shuffle,
                sort_within_batch=self.sort_within_batch,
            )
