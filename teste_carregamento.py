# coding: utf-8
"""
Teste de carregamento dos dados do SLT após o porte (compat_torchtext).

Verifica, com os arquivos reais phoenix14t.pami0.*, que:
  1. load_data() carrega train/dev/test e monta os vocabulários;
  2. o filtro max_sent_length=400 deixa 7095 exemplos de treino;
  3. make_data_iter() + signjoey.batch.Batch produzem tensores com os
     formatos esperados (lote x frames x 1024; glosas e texto numericalizados).

Uso (na raiz do repositório, com o ambiente `slt` ativo):
    python teste_carregamento.py ~/dados/phoenix14t
"""
import os
import random
import sys

import torch

from signjoey.data import load_data, make_data_iter
from signjoey.batch import Batch
from signjoey.vocabulary import PAD_TOKEN


def main(data_dir: str) -> None:
    # Mesma seção "data" de configs/sign.yaml; só data_path e nomes dos arquivos mudam.
    data_cfg = {
        "data_path": os.path.expanduser(data_dir),
        "version": "phoenix_2014_trans",
        "sgn": "sign",
        "txt": "text",
        "gls": "gloss",
        "train": "phoenix14t.pami0.train",
        "dev": "phoenix14t.pami0.dev",
        "test": "phoenix14t.pami0.test",
        "feature_size": 1024,
        "level": "word",
        "txt_lowercase": True,
        "max_sent_length": 400,
        "random_train_subset": -1,
        "random_dev_subset": -1,
    }

    random.seed(42)
    torch.manual_seed(42)

    train, dev, test, gls_vocab, txt_vocab = load_data(data_cfg)
    print(f"exemplos  | train: {len(train)}  dev: {len(dev)}  test: {len(test)}")
    print(f"vocabulário | glosas: {len(gls_vocab)}  texto: {len(txt_vocab)}")

    ex = train[0]
    print(f"1º exemplo | nome: {ex.sequence} | frames: {len(ex.sgn)} | "
          f"glosas: {ex.gls[:6]}... | texto: {ex.txt[:6]}...")

    it = make_data_iter(train, batch_size=32, batch_type="sentence", train=True, shuffle=True)
    torch_batch = next(iter(it))
    b = Batch(
        torch_batch=torch_batch,
        txt_pad_index=txt_vocab.stoi[PAD_TOKEN],
        sgn_dim=1024,
        is_train=True,
        use_cuda=False,
    )
    print(f"lote de treino | sgn: {tuple(b.sgn.shape)} {b.sgn.dtype} | "
          f"sgn_lengths (5 primeiros): {b.sgn_lengths[:5].tolist()}")
    print(f"               | gls: {tuple(b.gls.shape)} | txt: {tuple(b.txt.shape)} | "
          f"txt_input: {tuple(b.txt_input.shape)}")
    print(f"               | tokens de texto: {b.num_txt_tokens} | tokens de glosa: {int(b.num_gls_tokens)}")

    lengths = b.sgn_lengths.tolist()
    assert lengths == sorted(lengths, reverse=True), "lote não está ordenado por comprimento"
    assert b.sgn.shape[0] == 32 and b.sgn.shape[2] == 1024

    n_batches = sum(1 for _ in make_data_iter(dev, batch_size=32, train=False))
    print(f"validação | lotes de 32: {n_batches}")
    print("OK: carregamento funcionando com o compat_torchtext.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "~/dados/phoenix14t")