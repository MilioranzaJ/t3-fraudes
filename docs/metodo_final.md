# Método final — RootSIFT com orientação livre, máscara unida e refino com SAM

Melhor resultado da dupla dentro das regras do T3: **0,27535 no privado** e 0,27977 no público do Kaggle. Para comparação, prever tudo autêntico dá 0,1845 e 0,3039.

## Como funciona

1. **Pontos:** imagem em cinza, redimensionada para no máximo 1.800 px, CLAHE; SIFT (até 12.000 pontos) com descritores RootSIFT.
2. **Candidatos:** vizinhos mais próximos na própria imagem, teste de razão 0,72, excluindo vizinhos espaciais.
3. **Transformação sem depender da orientação:** o RANSAC afim recebe cada par nos dois sentidos (A→B e B→A). `h1` = número de pares explicados pela melhor transformação.
4. **Decisão:** fraude se `h1 ≥ 120`. O limiar foi escolhido no treino: é o maior S com 0 falso positivo nas 1.663 autênticas.
5. **Máscara:** suporte dos pontos inliers em cada lado. Origem e cópia vão como **uma** instância (união). Essa troca subiu o privado de 0,1999 para 0,2749.
6. **Refino com SAM** (`facebook/sam-vit-base`, pré-treinado genérico): a caixa dos pontos de cada lado é o prompt; a máscara do SAM é recortada perto dos pontos (variante `sam_and_hull`, escolhida no treino). Se o SAM devolver máscara vazia, fica a máscara do passo 5.

Código: `src/geometry/transform_uniqueness.py` (passos 1 a 3), `src/geometry/sam_refine.py` (passo 6) e `src/final_method/pipeline.py` (método completo, calibração e predição).

## Resultados

| Variante | S treino | S val | FP val | oF1 suplementares | Kaggle privado | Kaggle público |
| --- | --- | --- | --- | --- | --- | --- |
| Tudo autêntico | 0,4635 | 0,4636 | 0 | 0 | 0,1845 | 0,3039 |
| RootSIFT conservador (orientação original, 2 máscaras) | 0,4973 | 0,4981 | 0 | 0,0851 | 0,1999 | 0,2970 |
| Orientação livre, 2 máscaras | 0,4992 | 0,4992 | 0 | 0,1339 | — | — |
| Orientação livre + máscara unida | 0,5558 | 0,5551 | 0 | 0,3377 | 0,2749 | 0,2798 |
| **Orientação livre + máscara unida + SAM (final)** | **0,5588** | **0,5573** | **0** | **0,3501** | **0,2754** | **0,2798** |

Teste local (15%, rodado uma única vez): *a preencher com `notebooks/kaggle_local_test.ipynb`.*

## Protocolo

- Pesos e limiares escolhidos só no treino; o val e as 44 suplementares (sem as 4 que repetem imagens do treino) só conferem.
- O teste local é usado uma vez, no fim, com o mesmo método submetido ao Kaggle.
- Nenhum dado externo; o único modelo pré-treinado é o SAM genérico, sem pesos treinados nos dados da competição.
- Métrica: implementação do oF1 oficial em `src/evaluation/recod_f1.py`.
- Diagnóstico declarado: sondas no Kaggle (máscara de 1 pixel em toda imagem marcada) mediram que o método marca ~7% das autênticas do privado; elas não foram usadas para escolher limiares.

## Como reproduzir

**No Kaggle** (Accelerator None, Internet conforme indicado):

1. `notebooks/kaggle_sam_refine.ipynb` — Internet **On**. Baixa o SAM, salva em `sam_offline` e compara as variantes de máscara no treino, no val e nas suplementares.
2. `notebooks/kaggle_sam_submission.ipynb` — Internet **Off**; inputs: competição + Output do passo 1. Gera `submission.csv`.
3. `notebooks/kaggle_local_test.ipynb` — Internet **Off**; inputs: competição + Output do passo 1; trocar `RODAR_TESTE = True`. Gera `predicoes_teste.csv`, as métricas complementares e a ablação no teste.

**Localmente ou no cluster** (com a pasta da competição e o SAM salvo):

```bash
scripts/train.sh /caminho/da/competicao /caminho/sam_offline
scripts/predict.sh /caminho/da/competicao /caminho/sam_offline data/splits/val.csv outputs/final/predicoes_val.csv
scripts/predict.sh /caminho/da/competicao /caminho/sam_offline data/splits/test.csv outputs/final/predicoes_teste.csv --allow-test
```

`train.sh` recalcula o limiar `h1` no treino (0 FP) e, com o SAM, a variante de máscara. `predict.sh` gera o CSV de predições e calcula S, acurácia, precisão, revocação, F1, matriz de confusão e oF1 nas forjadas detectadas (`src/final_method/score.py`).

## Referências

- D. Lowe. *Distinctive Image Features from Scale-Invariant Keypoints*. IJCV, 2004.
- R. Arandjelović, A. Zisserman. *Three things everyone should know to improve object retrieval* (RootSIFT). CVPR, 2012.
- M. Fischler, R. Bolles. *Random Sample Consensus*. Communications of the ACM, 1981.
- I. Amerini et al. *A SIFT-Based Forensic Method for Copy–Move Attack Detection and Transformation Recovery*. IEEE TIFS, 2011.
- A. Kirillov et al. *Segment Anything*. ICCV, 2023.
