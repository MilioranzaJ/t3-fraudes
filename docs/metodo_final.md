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

## Resultados históricos

| Variante | S treino | S val | FP val | oF1 suplementares | Kaggle privado | Kaggle público |
| --- | --- | --- | --- | --- | --- | --- |
| Tudo autêntico | 0,4635 | 0,4636 | 0 | 0 | 0,1845 | 0,3039 |
| RootSIFT conservador (orientação original, 2 máscaras) | 0,4973 | 0,4981 | 0 | 0,0851 | 0,1999 | 0,2970 |
| Orientação livre, 2 máscaras | 0,4992 | 0,4992 | 0 | 0,1339 | — | — |
| Orientação livre + máscara unida | 0,5558 | 0,5551 | 0 | 0,3377 | 0,2749 | 0,2798 |
| **Orientação livre + máscara unida + SAM (final)** | **0,5588** | **0,5573** | **0** | **0,3501** | **0,2754** | **0,2798** |

Os números históricos da tabela foram calculados com a implementação anterior. Use a avaliação oficial da versão revisada para os números finais do relatório. Os escores de competição vieram do Kaggle e devem ser acompanhados da captura e do link da versão submetida.

## Protocolo revisado

- O split usa semente 2026, agrupamento por `case_id` e estratificação pelo tipo de caso. São 1.925 casos de treino e 413 em cada partição de validação e teste.
- O pipeline carrega um SAM público com pesos congelados. Na validação, escolhe a combinação de limiar e variante com maior S oficial, desempata por menos falsos positivos e depois pelo maior limiar. As suplementares podem ser usadas para diagnóstico independente.
- A calibração registra três variações da geometria e das máscaras, a variante selecionada e a configuração histórica `120 / sam_and_hull`. Todas usam o limiar selecionado para a comparação incremental, exceto a referência histórica. A tabela da versão revisada deve vir do campo `ablation` de `calibration.json`. A linha `with_sam_and_hull` usa o limiar selecionado e permite medir o efeito do SAM.
- O teste final usa a configuração congelada uma vez. Se já houve uma avaliação, preserve suas predições e compute as métricas oficiais a partir delas. Ajustes posteriores devem ser identificados como outra versão.
- Os notebooks de inferência usam o mesmo código e verificam os mesmos arquivos do SAM pelo hash. Guarde os relatórios de execução para comparar configuração, checkpoint, dispositivo e uso efetivo do refino.
- O código oficial de métrica e RLE é creditado em `third_party/recodai_f1/README.md`. O detector, a política de união, a escolha de prompts e o uso do SAM como refino compõem o pipeline do grupo. Cite também qualquer ideia ou trecho reaproveitado de soluções públicas, se aplicável.
- O diagnóstico histórico com máscaras de um pixel foi feito no Kaggle. A documentação histórica registra que essas sondas estimaram cerca de 7% de falsos positivos nas autênticas do privado e declara que elas não orientaram a escolha do limiar.

## Resultados e evidências a preencher

- **Validação:** arquivar a curva e os resultados de ablação oficiais. Discutir o risco de sobreajuste ao testar várias combinações.
- **Teste local:** relatar S, acurácia, precisão, revocação, F1, matriz de confusão, oF1 nas forjadas detectadas e os resultados do baseline clássico congelado. O all-authentic vale **357/770 = 0,46364** nesse split. Anexar CSV, manifesto e relatório de métricas.
- **Análise de erros e custo:** ilustrar verdadeiros e falsos positivos, fraudes perdidas e máscaras fragmentadas. Registrar calibragem, hardware e segundos por imagem. A avaliação final inclui o baseline clássico com o limiar fixado na validação.
- **Competição:** anexar link da versão e captura dos dois scores. Calcular a posição correspondente no ranking privado final e discutir a diferença em relação ao teste local. Se os artefatos do Kaggle divergirem da configuração ou do pós-processamento local, identificá-los como versões distintas.

Consulte o [README](../README.md) para os comandos e os artefatos de execução.

## Referências

- D. Lowe. *Distinctive Image Features from Scale-Invariant Keypoints*. IJCV, 2004.
- R. Arandjelović, A. Zisserman. *Three things everyone should know to improve object retrieval* (RootSIFT). CVPR, 2012.
- M. Fischler, R. Bolles. *Random Sample Consensus*. Communications of the ACM, 1981.
- I. Amerini et al. *A SIFT-Based Forensic Method for Copy–Move Attack Detection and Transformation Recovery*. IEEE TIFS, 2011.
- A. Kirillov et al. *Segment Anything*. ICCV, 2023.
