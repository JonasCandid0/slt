# Resultados — Reprodução de Camgoz et al. (2020), Etapa 1

Dados: Phoenix-2014T, features pami0 (treino 7.095 após filtro de 400 frames, dev 519, teste 642).
Métricas finais com os beams escolhidos no dev (WER: menor = melhor; BLEU-4: maior = melhor).

| Versão | Mudança | Config | Dev WER | Dev BLEU-4 | Teste WER | Teste BLEU-4 | Decisão |
|---|---|---|---|---|---|---|---|
| Artigo, Tab. 4 (λR = λT = 1) | — | — | 35,13 | 21,73 | 33,75 | 21,22 | Referência da V1 |
| V1 | Reprodução fiel (λR = λT = 1) | configs/etapa1_v1.yaml | 40,65 | 21,12 | 39,47 | 20,30 | Levar o codificador; adaptar os pesos das losses |
| Artigo, Tab. 4 (λR = 5) | — | — | 24,61 | 22,12 | 24,49 | 21,80 | Referência da V2 |
| V2 | λR = 5 (só isso muda) | configs/etapa1_v2.yaml | 27,30 | 21,06 | 26,53 | 21,31 | Levar pesos ajustáveis por tarefa; reprodução bem-sucedida |

## V1

- Código: fork de neccam/slt, commit base 9058882, portado para PyTorch 2.11 (compat_torchtext, verbose, weights_only, div com rounding_mode floor).
- Treino: 10/12/2026, 19:05–19:24, GPU 0, 11.000 passos; parou pela regra do código (sem melhora no patamar anterior da taxa).
- Melhor checkpoint: passo 9.200 (BLEU-4 guloso no dev 20,04). Arquivo 9200.ckpt (319 MB), fora do git. NÃO APAGAR.
- Teste: beam CTC 10, beam de tradução 6, alpha 4.
- Leitura: tradução reproduzida (−0,9 BLEU-4 no teste); WER +5,7, atribuído à escolha do checkpoint pelo BLEU e à parada antecipada.

## V2

- Única mudança em relação à V1: recognition_loss_weight 1.0 → 5.0 (λR = 5). Semente, dados, arquitetura e regra de parada iguais.
- Treino: 11/12/2026, 00:52–01:15, GPU 2 (--gpu_id 2); parou pela regra do código com a taxa em 8,2e-5. Teste automático ao fim (até 01:30).
- Melhor checkpoint: passo 12.400 (dev guloso: WER 27,92, BLEU-4 20,52). Arquivo 12400.ckpt, fora do git. NÃO APAGAR.
- Teste: beam CTC 5, beam de tradução 5, alpha 1.
- Leitura: WER caiu 12,9 pontos em relação à V1 (39,47 → 26,53) e o BLEU-4 subiu 1,0. Deleções 30,41 → 10,52; substituições 7,77 → 12,87. Ficou 2,0 de WER e 0,5 de BLEU-4 abaixo do artigo no teste. Confirma que a diferença de escala entre CTC e entropia cruzada prejudicava o reconhecimento com pesos iguais.
- Resultados do teste no train.log (o teste rodou dentro do treino; não há test.log separado).

Relatório completo: https://claude.ai/artifact/65FavDKEmS9SnB75h4FuDz