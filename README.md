# T3 — Detecção de fraudes por cópia e colagem em imagens científicas

Método final da dupla para o T3 de Visão Computacional, baseado na competição Kaggle [Recod.ai/LUC — Scientific Image Forgery Detection](https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection): **RootSIFT com estimativa da transformação independente da orientação dos pares, máscara unida (origem + cópia numa instância) e refino da máscara com SAM**.

| | S val | FP no val | oF1 suplementares | Kaggle privado | Kaggle público |
| --- | --- | --- | --- | --- | --- |
| Tudo autêntico | 0,4636 | 0 | 0 | 0,1845 | 0,3039 |
| **Método final** | **0,5573** | **0 / 357** | **0,3501** | **0,2754** | **0,2798** |

Descrição completa, ablação e protocolo: [`docs/metodo_final.md`](docs/metodo_final.md).

## Estrutura

| Caminho | Conteúdo |
| --- | --- |
| `src/geometry/transform_uniqueness.py` | RootSIFT global e hipóteses afins sem depender da orientação dos pares |
| `src/geometry/sam_refine.py` | refino da máscara com SAM (`facebook/sam-vit-base`) |
| `src/final_method/pipeline.py` | método completo: `calibrate` (escolhe o limiar no treino) e `predict` |
| `src/final_method/score.py` | S oficial e métricas complementares a partir de um CSV de predições |
| `src/baselines/` | SIFT/ORB e RootSIFT por painéis (base do detector) |
| `src/evaluation/recod_f1.py` | implementação do oF1 usada nos experimentos |
| `third_party/recodai_f1/` | métrica oficial do Kaggle, sem modificações |
| `src/data/create_splits.py`, `data/splits/` | divisão treino/val/teste (70/15/15) agrupada por `case_id`, semente 2026 |
| `data/flagged_base120.csv` | imagens de treino, val e suplementares marcadas com `h1 ≥ 120` (usado na calibração do SAM) |
| `notebooks/` | notebooks autocontidos para o Kaggle (código embutido) |
| `scripts/` | `train.sh`, `predict.sh` e os geradores dos notebooks |

## Como rodar

Instalação: `pip install -r requirements.txt`.

**No Kaggle** (Accelerator None):

1. `notebooks/kaggle_sam_refine.ipynb` — Internet **On**; input: competição. Baixa o SAM, salva em `sam_offline` e compara as variantes de máscara.
2. `notebooks/kaggle_sam_submission.ipynb` — Internet **Off**; inputs: competição + Output do passo 1. Gera `submission.csv`.
3. `notebooks/kaggle_local_test.ipynb` — Internet **Off**; inputs: competição + Output do passo 1; trocar `RODAR_TESTE = True`. Avalia o teste local uma única vez.

**Localmente** (com a pasta da competição e o SAM salvo):

```bash
scripts/train.sh /caminho/da/competicao /caminho/sam_offline
scripts/predict.sh /caminho/da/competicao /caminho/sam_offline data/splits/val.csv outputs/final/predicoes_val.csv
scripts/predict.sh /caminho/da/competicao /caminho/sam_offline data/splits/test.csv outputs/final/predicoes_teste.csv --allow-test
```

Testes: `pytest -q`.

## Regras respeitadas

- Só os dados de treino da competição (mais as imagens suplementares, usadas apenas como validação independente).
- Único modelo pré-treinado: SAM genérico; nenhum peso treinado por terceiros nos dados da competição.
- Limiares e variantes escolhidos no treino; val e suplementares só conferem; teste local usado uma vez.
- Submissão no Kaggle com o mesmo método do teste local, sem internet.
