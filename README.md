# Trabalho-final-computacao-aplicada


```r
source("script.R")
```

O script carrega os dez lotes em ordem temporal, mostra resumos no console e
gera graficos de distribuicao de classes e boxplots. A PCA apresenta
um resumo textual no console, com variancia explicada e medias e desvios por lote.
As tabelas
`distribuicaoClasses`, `qualidadeDados` e `estatisticasAtributos` ficam no ambiente.
Os graficos do ggplot2 tambem ficam nos objetos `graficoClasses` e `graficoBoxplot`,
permitindo exibi-los novamente com `print()`. A tabela da PCA fica em `resumoPCA`.

A primeira preparacao usa o Lote 1 para treino e o Lote 2 para teste. Apenas
`X1` a `X128` entram como preditores; `BATCH` e `CLASS` ficam separados.
O escore-Z, a identificacao de atributos constantes e a selecao por correlacao
sao ajustados somente no treino. A remocao de outliers esta desativada por padrao.
Quando ativada, uma amostra de treino e removida se algum atributo estiver fora
dos limites de 1,5 IQR estimados no proprio treino. Os rotulos correspondentes
tambem sao removidos; o teste permanece intacto. Nao ha
reamostragem de classes nesta etapa.

Para preparar outras rodadas temporais, reutilize a funcao:

```r
expandida <- prepararDados(lotesTreinamento = 1:4, loteTeste = 5)
deslizante <- prepararDados(lotesTreinamento = 4, loteTeste = 5)
# Para comparar posteriormente sem remover outliers:
semRemocao <- prepararDados(1, 2, removerOutliers = FALSE)
```

A PCA e exclusivamente exploratoria: e ajustada no Lote 1 e aplicada aos demais,
sem substituir os atributos dos classificadores.

O experimento de referencia treina MLP e Random Forest exclusivamente no Lote 1
e avalia os mesmos modelos nos Lotes 2 a 10. Normalizacao e selecao de atributos
tambem permanecem fixas, ajustadas no Lote 1. As matrizes de confusao ficam em
`resultadosMlpReferencia` e `resultadosRfReferencia`; as metricas, em
`metricasReferencia`; e o grafico, em `graficoReferencia`.

O CSV e o grafico PNG da referencia sao salvos na subpasta `referencia/` da
execucao. F1 Macro e sensibilidade Macro
sao calculados sobre as classes presentes no lote de teste, preservando as seis
classes na matriz de confusao.

O script executa o experimento completo: referencia, nove rodadas de janela
expandida e nove de janela deslizante, para MLP e Random Forest. Sao mantidas
500 iteracoes na MLP e 500 arvores na RF. A normalizacao e a selecao de atributos sao
reajustadas apenas no treino de cada rodada adaptativa.

As flags ficam no inicio de `script.R`:

```r
usarKFold <- FALSE
retomarProgresso <- TRUE
neuroniosMLPSemFolds <- 5L
```

Com `usarKFold = FALSE`, o treinamento usa `method = "none"`, sem validacao
cruzada e sem busca automatica de hiperparametros. A MLP usa uma camada oculta
com 5 neuronios; a RF usa `mtry = floor(sqrt(p))`, onde `p` e o numero de atributos
selecionados no treino da rodada. Essas configuracoes sao fixadas sem consultar
os lotes de teste. A avaliacao temporal nos lotes futuros continua sendo feita.
Com `usarKFold = TRUE`, volta a busca de dez configuracoes usando dez folds.

Os resultados e checkpoints ficam em `Resultados/sem_folds/` ou
`Resultados/com_folds/`, conforme a flag. Os arquivos antigos em
`Resultados/referencia/` permanecem como registros da execucao anterior.

O progresso e salvo automaticamente apos cada modelo treinado e cada avaliacao,
na subpasta `checkpoints/`. Para retomar, execute novamente `source("script.R")`
com `retomarProgresso = TRUE`. Modelos e avaliacoes compativeis sao carregados,
e as etapas ainda nao concluidas sao executadas. Dados, pre-processamento,
configuracoes e versoes dos pacotes sao considerados na identificacao dos modelos;
os dados de teste e o calculo das metricas tambem identificam cada avaliacao.

Um treinamento interrompido antes de terminar precisa ser refeito; os modelos
anteriores ja salvos sao preservados. Progresso de execucoes antigas que nao foi
salvo nao e recuperado automaticamente. `retomarProgresso = FALSE` ignora os
checkpoints existentes e refaz o experimento, salvando os novos resultados.

A secao 5 compara as tres estrategias nos mesmos lotes e com as mesmas metricas.
`metricasFinais` contem as 54 avaliacoes (3 estrategias x 2 modelos x 9 lotes),
`resumoFinal` contem as medias simples entre lotes e `graficoComparacao` apresenta
a evolucao temporal por modelo. Ao concluir, os arquivos ficam na subpasta
`comparacao/` da execucao selecionada:

- `metricas_por_lote.csv`
- `medias_por_estrategia.csv`
- `comparacao_temporal.png`
- `matrizes_confusao.rds` (leitura com `readRDS()`)

Com folds ligados, a execucao pode levar tempo devido ao ajuste dos
hiperparametros em cada rodada. Os workers paralelos sao usados apenas nesse
modo e sao encerrados tambem se ocorrer um erro de treinamento.
