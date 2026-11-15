# Trabalho-final-computacao-aplicada


```r
source("script.R")
```

O script carrega os dez lotes em ordem temporal, mostra resumos no console e
gera graficos de distribuicao de classes, boxplots e correlacao. A PCA apresenta
um resumo textual no console, com variancia explicada e medias e desvios por lote.
As tabelas
`distribuicaoClasses`, `qualidadeDados` e `estatisticasAtributos` ficam no ambiente.
Os graficos do ggplot2 tambem ficam nos objetos `graficoClasses` e `graficoBoxplot`,
permitindo exibi-los novamente com `print()`. A tabela da PCA fica em `resumoPCA`.

A primeira preparacao usa o Lote 1 para treino e o Lote 2 para teste. Apenas
`X1` a `X128` entram como preditores; `BATCH` e `CLASS` ficam separados.
O escore-Z, a identificacao de atributos constantes e a selecao por correlacao
sao ajustados somente no treino, apos a remocao de outliers. Uma amostra de treino
e removida se algum atributo estiver fora dos limites de 1,5 IQR estimados no
proprio treino. Os rotulos correspondentes tambem sao removidos; o teste permanece
intacto. O console mostra as contagens antes e depois por classe. Nao ha
reamostragem de classes nesta etapa.

Para preparar outras rodadas temporais, reutilize a funcao:

```r
expandida <- prepararDados(lotesTreinamento = 1:4, loteTeste = 5)
deslizante <- prepararDados(lotesTreinamento = 4, loteTeste = 5)
# Para comparar posteriormente sem remover outliers:
semRemocao <- prepararDados(1, 2, removerOutliers = FALSE)
```

A PCA e exclusivamente exploratoria: e ajustada no Lote 1 e aplicada aos demais,
sem substituir os atributos dos classificadores. Os experimentos de classificacao
ainda nao estao implementados.
