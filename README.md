# T3 — Detecção de cópia e colagem em imagens científicas

O pipeline usa autocorrespondência RootSIFT, estima a transformação afim com RANSAC, une as regiões de origem e cópia e permite refinar a máscara com o SAM público `facebook/sam-vit-base`.

A submissão histórica documentada obteve **0,27535 privado** e **0,27977 público**. A calibração descrita abaixo gera a configuração da versão revisada. Veja [protocolo, resultados históricos e itens do relatório](docs/metodo_final.md).

## Teste local arquivado

Os [artefatos da avaliação local](resultados/teste_local/) registram o resultado com limiar 120 e variante de máscara `sam_and_hull`. O recálculo das predições arquivadas com a métrica oficial confirmou **S = 0,55236**. O controle tudo autêntico obteve **S = 0,46364**.

Para recalcular o escore a partir das predições salvas, instale as dependências e indique a raiz dos dados oficiais da competição, que contém `train_images/` e `train_masks/`. O comando só pontua o CSV existente.

~~~bash
python -m src.final_method.score \
  --predictions resultados/teste_local/predicoes_teste.csv \
  --split-csv data/splits/test.csv \
  --data-root /caminho/da/competicao
~~~

O [manifesto](resultados/teste_local/predicoes_teste.manifest.csv) identifica cada imagem na mesma ordem das predições. Um mesmo `case_id` pode aparecer nas classes autêntica e forjada, por isso a correspondência usa também o caminho da imagem. Os [registros da calibração histórica](resultados/calibracao_historica/) documentam a seleção nos notebooks. O `calibration.json` consumido por `predict.sh` é gerado pelo fluxo revisado abaixo.

## Reprodução

Instale com `python -m pip install -r requirements.txt` e execute a partir da raiz do repositório. Obtenha a pasta `sam_offline` pelo notebook `notebooks/kaggle_sam_refine.ipynb` ou exporte localmente o mesmo checkpoint e processador do Hugging Face. Os CSVs com a divisão por caso estão em `data/splits/`.

```bash
scripts/train.sh /caminho/da/competicao /caminho/sam_offline
scripts/predict.sh /caminho/da/competicao /caminho/sam_offline
```

O primeiro comando seleciona o limiar e o pós-processamento na validação e salva `outputs/final/calibration.json`, com a ablação, o custo e os SHA-256 dos arquivos do SAM. O detector geométrico e o SAM congelado dispensam treinamento de pesos. Defina `T3_DEVICE=cuda` para usar GPU nos scripts. `T3_CONFIG` permite apontar a predição para uma cópia congelada de `calibration.json`.

Congele e arquive a configuração antes da avaliação final. Se o teste ainda estiver intacto, faça a avaliação uma vez com um dos fluxos abaixo.

- **Local:** `scripts/predict.sh /caminho/da/competicao /caminho/sam_offline data/splits/test.csv outputs/final/predicoes_teste.csv --allow-test`.
- **Kaggle:** anexe a competição e os artefatos `sam_offline` e `calibration.json` a `notebooks/kaggle_local_test.ipynb`, com internet desativada, e habilite `RODAR_TESTE`.
- **Submissão à competição:** use os mesmos artefatos no notebook `notebooks/kaggle_sam_submission.ipynb` com internet desativada. Ele valida os IDs e gera `submission.csv`.

O CSV local tem duas colunas, `case_id,annotation`. Guarde o arquivo `predicoes_teste.manifest.csv` ao lado dele, na mesma ordem. Ele mapeia cada linha ao caminho da imagem, pois o teste local permite a presença do mesmo caso nas duas classes. Para reavaliar predições, use `python -m src.final_method.score --predictions outputs/final/predicoes_teste.csv --split-csv data/splits/test.csv --data-root /caminho/da/competicao`. O avaliador também aceita a exportação histórica com `image_path` na própria tabela.

Testes: `python -m pytest -q`. A implementação oficial exigida pelo T3 fica em `third_party/recodai_f1/`.

## Fechamento do código

1. Confirme a disponibilidade da competição e dos arquivos do SAM. No Kaggle, o notebook `kaggle_sam_refine.ipynb` prepara o output `sam_offline`. Os notebooks de inferência e validação rodam com **Internet Off**.
2. Rode a calibração em `data/splits/val.csv` com `scripts/train.sh` ou `notebooks/kaggle_calibracao_validacao.ipynb`. Arquive `calibration.json` e confira a curva, as ablações, os falsos positivos e os hashes. Use os campos `config` e `sam_sha256` como referência congelada.
3. Confirme se o teste local já foi executado. Se houver uma execução anterior, recupere as predições, o manifesto ou as colunas históricas de identificação, os logs e a configuração originais. Recalcule as métricas a partir desses arquivos. Se o teste estiver intacto, execute uma vez após congelar o método e guarde as predições, os manifestos, o JSON de métricas e o relatório da execução. O all-authentic esperado no teste local é 357/770.
4. Rode o notebook de submissão com o mesmo `calibration.json` e o mesmo `sam_offline`. Confira o CSV contra `sample_submission.csv`, o tempo de execução e o relatório da inferência. Compare os hashes e a configuração com a execução local antes de associar o score do Kaggle ao método.
5. Rode `python -m pytest -q` com Numba instalado. Inclua no commit os scripts, notebooks, split CSVs, `calibration.json`, predições, manifestos e relatórios de métricas. Como `outputs/` é ignorado, mova os artefatos finais para uma pasta rastreada antes de adicioná-los ao Git. Os pesos e os dados permanecem como insumos externos documentados.

Para regenerar os notebooks de calibração, teste e submissão a partir do código rastreado:

```bash
python scripts/build_kaggle_calibration_notebook.py
python scripts/build_kaggle_local_test_notebook.py
python scripts/build_kaggle_sam_submission.py
```
