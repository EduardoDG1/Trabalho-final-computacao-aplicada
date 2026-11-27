library(caret)
library(corrplot)
library(ggplot2)
library(MLmetrics)
library(doParallel)
library(tictoc)

rm(list=ls())

set.seed(123)

# 1. Localizar os arquivos e ordenar os lotes cronologicamente.
arquivos <- list.files(
  path = "Dataset",
  pattern = "^batch[0-9]+\\.dat$",
  full.names = TRUE
)

lotes <- as.integer(sub("^batch([0-9]+)\\.dat$", "\\1", basename(arquivos)))
ordem <- order(lotes)
arquivos <- arquivos[ordem]
lotes <- lotes[ordem]

if (!identical(lotes, seq_len(10))) {
  stop("A pasta Dataset deve conter os arquivos batch1.dat a batch10.dat.")
}

# 2. Carregar cada lote, preservando sua identificacao.
datasets <- setNames(vector("list", length(arquivos)), paste0("batch", lotes))
atributos <- paste0("X", seq_len(128))

for (i in seq_along(arquivos)) {
  linhas <- readLines(arquivos[i], warn = FALSE)
  dados <- strsplit(trimws(linhas), "\\s+")

  # Cada linha deve conter a classe e os 128 atributos em ordem.
  formato_valido <- vapply(dados, function(linha) {
    length(linha) == 129L &&
      linha[1] %in% as.character(1:6) &&
      identical(sub(":.*$", "", linha[-1]), as.character(seq_len(128)))
  }, logical(1))

  if (!all(formato_valido)) {
    stop("Formato inesperado no arquivo: ", arquivos[i])
  }

  y <- as.integer(vapply(dados, `[`, character(1), 1))
  X <- do.call(rbind, lapply(dados, function(linha) {
    as.numeric(sub("^[0-9]+:", "", linha[-1]))
  }))
  colnames(X) <- atributos

  datasets[[i]] <- data.frame(
    BATCH = lotes[i],
    CLASS = factor(y, levels = 1:6),
    X
  )
}

# 3. Mostrar uma descricao simples de cada lote no console.
# BATCH e CLASS sao identificadores; apenas X1 a X128 sao preditores.
for (i in seq_along(datasets)) {
  lote <- datasets[[i]]
  contagem <- table(lote$CLASS)
  distribuicao <- data.frame(
    Classe = names(contagem),
    Amostras = as.integer(contagem),
    Percentual = round(100 * as.integer(contagem) / nrow(lote), 2)
  )

  cat("\n--- Lote", lotes[i], "---\n")
  cat("Amostras:", nrow(lote), "\n")
  cat("Atributos numericos:", length(atributos), "\n")
  cat("Classes presentes:", sum(contagem > 0), "de 6\n")
  cat("Valores ausentes:", sum(is.na(lote)), "\n")
  cat("Distribuicao das classes (percentual em %):\n")
  print(distribuicao, row.names = FALSE)
}

cat("\nTotal de amostras:", sum(vapply(datasets, nrow, integer(1))), "\n")

################################################################################
# 2. ANALISE EXPLORATORIA                                                      #
################################################################################

# Esta uniao serve apenas para descricao e graficos
dados <- do.call(rbind, datasets)
rownames(dados) <- NULL

# 2.1. Distribuicao das classes por lote, incluindo classes ausentes.
distribuicaoClasses <- as.data.frame(table(
  Lote = factor(dados$BATCH, levels = lotes), Classe = dados$CLASS
))
names(distribuicaoClasses)[3] <- "Amostras"
distribuicaoClasses$Percentual <- with(distribuicaoClasses,
  100 * Amostras / ave(Amostras, Lote, FUN = sum)
)

graficoClasses <- ggplot(distribuicaoClasses,
                        aes(x = Lote, y = Amostras, fill = Classe)) +
  geom_col(position = "dodge") +
  labs(title = "Distribuicao das classes ao longo dos lotes",
       x = "Lote", y = "Numero de amostras") +
  theme_minimal()
print(graficoClasses)

# 2.2. Verificacao de qualidade: interromper antes de ajustar transformacoes
# se houver valores ausentes ou infinitos. Nao ha imputacao automatica.
qualidadeDados <- do.call(rbind, lapply(seq_along(datasets), function(i) {
  X <- as.matrix(datasets[[i]][, atributos, drop = FALSE])
  data.frame(Lote = lotes[i], Ausentes = sum(is.na(X)),
             Infinitos = sum(is.infinite(X)))
}))
print(qualidadeDados, row.names = FALSE)
if (any(qualidadeDados$Ausentes > 0 | qualidadeDados$Infinitos > 0)) {
  stop("Existem valores ausentes ou infinitos; revisar antes de prosseguir.")
}

# 2.3. Estatisticas de todos os atributos nos lotes 1, 5 e 10.
estatisticasAtributos <- do.call(rbind, lapply(c(1, 5, 10), function(b) {
  do.call(rbind, lapply(atributos, function(variavel) {
    valores <- datasets[[paste0("batch", b)]][[variavel]]
    data.frame(Lote = b, Atributo = variavel, Media = mean(valores),
               Mediana = median(valores), DesvioPadrao = sd(valores),
               Minimo = min(valores), Maximo = max(valores))
  }))
}))

# Atributos escolhidos previamente apenas para facilitar a leitura dos graficos.
# A tabela estatisticasAtributos preserva o resumo das 128 variaveis.
atributosExemplo <- c("X1", "X9", "X17", "X25")
print(subset(estatisticasAtributos, Atributo %in% atributosExemplo),
      row.names = FALSE)
dadosBoxplot <- do.call(rbind, lapply(atributosExemplo, function(variavel) {
  data.frame(Lote = factor(dados$BATCH, levels = lotes),
             Atributo = variavel, Valor = dados[[variavel]])
}))
graficoBoxplot <- ggplot(dadosBoxplot, aes(x = Lote, y = Valor)) +
  geom_boxplot(outlier.alpha = 0.15) +
  facet_wrap(~ Atributo, scales = "free_y") +
  labs(title = "Distribuicao dos atributos por lote", x = "Lote", y = "Valor original") +
  theme_minimal()
print(graficoBoxplot)

################################################################################
# 3. PREPARACAO DOS DADOS SEM VAZAMENTO TEMPORAL                                #
################################################################################

# A funcao sera reutilizada em cada rodada das janelas expandida e deslizante.
# Ex.: prepararDados(1:4, 5) ou prepararDados(4, 5).
# Nao utiliza createDataPartition nem validacao cruzada aleatoria.
prepararDados <- function(lotesTreinamento, loteTeste, cutoff = 0.95,
                         removerOutliers = TRUE) {
  if (!is.logical(removerOutliers) || length(removerOutliers) != 1L ||
      is.na(removerOutliers)) {
    stop("removerOutliers deve ser TRUE ou FALSE.")
  }
  if (length(lotesTreinamento) == 0L || length(loteTeste) != 1L ||
      any(!lotesTreinamento %in% lotes) || !loteTeste %in% lotes ||
      any(lotesTreinamento >= loteTeste) || anyDuplicated(lotesTreinamento)) {
    stop("Use lotes de treinamento distintos e anteriores ao lote de teste.")
  }
  

  # 3.1. Divisao cronologica e separacao dos rotulos.
  treino <- do.call(rbind, datasets[paste0("batch", lotesTreinamento)])
  teste <- datasets[[paste0("batch", loteTeste)]]
  dadosTreinamento <- treino[, atributos, drop = FALSE]
  rotulosTreinamento <- treino$CLASS
  dadosTeste <- teste[, atributos, drop = FALSE]
  rotulosTeste <- teste$CLASS
  
  # Converter os rótulos para nomes válidos no R
  niveis <- make.names(levels(datasets[[1]]$CLASS))
  
  rotulosTreinamento <- factor(
    make.names(as.character(rotulosTreinamento)),
    levels = niveis
  )
  
  rotulosTeste <- factor(
    make.names(as.character(rotulosTeste)),
    levels = niveis
  )

  # 3.2. Remocao de outliers pelo criterio de 1,5 * IQR da aula.
  # Limites estimados apenas no treino, antes da normalizacao.
  # Remover toda linha com pelo menos um atributo fora dos limites.
  # Use removerOutliers = FALSE para comparar sem exclusao posteriormente.
  limitesOutliers <- t(vapply(dadosTreinamento, function(x) {
    quartis <- quantile(x, c(0.25, 0.75), names = FALSE)
    amplitude <- quartis[2] - quartis[1]
    c(Inferior = quartis[1] - 1.5 * amplitude,
      Superior = quartis[2] + 1.5 * amplitude)
  }, numeric(2)))
  indicadoresOutliers <- vapply(atributos, function(variavel) {
    x <- dadosTreinamento[[variavel]]
    x < limitesOutliers[variavel, "Inferior"] |
      x > limitesOutliers[variavel, "Superior"]
  }, logical(nrow(dadosTreinamento)))
  outlierLinhas <- rowSums(indicadoresOutliers) > 0
  resumoOutliers <- data.frame(
    Classe = levels(rotulosTreinamento),
    Amostras = as.integer(table(rotulosTreinamento)),
    ComExtremos = as.integer(table(rotulosTreinamento[outlierLinhas]))
  )
  resumoOutliers$Removidas <- if (removerOutliers) resumoOutliers$ComExtremos else 0L
  resumoOutliers$Restantes <- resumoOutliers$Amostras - resumoOutliers$Removidas

  if (removerOutliers) {
    dadosTreinamento <- dadosTreinamento[!outlierLinhas, , drop = FALSE]
    rotulosTreinamento <- rotulosTreinamento[!outlierLinhas]
    if (nrow(dadosTreinamento) < 2L) {
      stop("A remocao de outliers deixou menos de duas amostras no treino.")
    }
    classesEliminadas <- resumoOutliers$Classe[
      resumoOutliers$Amostras > 0 & resumoOutliers$Restantes == 0
    ]
    if (length(classesEliminadas) > 0L) {
      warning("Classes sem amostras apos remover outliers: ",
              paste(classesEliminadas, collapse = ", "))
    }
  }

  # 3.3. Remover atributos constantes no treino antes do escore-Z.
  desvios <- vapply(dadosTreinamento, sd, numeric(1))
  atributosConstantes <- names(desvios)[desvios == 0]
  atributosVariaveis <- setdiff(atributos, atributosConstantes)
  if (length(atributosVariaveis) < 2L) {
    stop("Treinamento com menos de dois atributos variaveis.")
  }
  dadosTreinamento <- dadosTreinamento[, atributosVariaveis, drop = FALSE]
  dadosTeste <- dadosTeste[, atributosVariaveis, drop = FALSE]

  # 3.4. Normalizacao Z-Score: ajustar no treino e aplicar em ambos.
  normalizacaoParametros <- preProcess(dadosTreinamento,
                                       method = c("center", "scale"))
  dadosTreinamento <- predict(normalizacaoParametros, dadosTreinamento)
  dadosTeste <- predict(normalizacaoParametros, dadosTeste)

  # 3.5. Selecao por correlacao estimada exclusivamente no treino.
  dadosCorrelacao <- cor(dadosTreinamento)
  indicesCorrelacaoForte <- findCorrelation(dadosCorrelacao, cutoff = cutoff)
  atributosCorrelacionados <- colnames(dadosCorrelacao)[indicesCorrelacaoForte]
  atributosSelecionados <- setdiff(atributosVariaveis, atributosCorrelacionados)
  # Selecionar pelos nomes tambem funciona quando nenhum atributo e removido.
  dadosTreinamento <- dadosTreinamento[, atributosSelecionados, drop = FALSE]
  dadosTeste <- dadosTeste[, atributosSelecionados, drop = FALSE]

  # Nao aplicar reamostragem de classes nesta etapa.
  # As contagens documentam o desbalanceamento para a escolha dos modelos.
  # Alguns lotes nao possuem a classe 6. Reamostragem nao recupera uma classe
  # ausente no treino
  list(dadosTreinamento = dadosTreinamento, rotulosTreinamento = rotulosTreinamento,
       dadosTeste = dadosTeste, rotulosTeste = rotulosTeste,
       normalizacaoParametros = normalizacaoParametros,
       atributosConstantes = atributosConstantes,
       atributosCorrelacionados = atributosCorrelacionados,
       atributosSelecionados = atributosSelecionados,
       dadosCorrelacao = dadosCorrelacao, limitesOutliers = limitesOutliers,
       resumoOutliers = resumoOutliers, outlierLinhas = outlierLinhas,
       removerOutliers = removerOutliers,
       lotesTreinamento = lotesTreinamento, loteTeste = loteTeste)
}

# Primeira rodada: Lote 1 para treino e Lote 2 para teste.
preparacao <- prepararDados(lotesTreinamento = 1, loteTeste = 2,
                           removerOutliers = TRUE)
dadosTreinamento <- preparacao$dadosTreinamento
rotulosTreinamento <- preparacao$rotulosTreinamento
dadosTeste <- preparacao$dadosTeste
rotulosTeste <- preparacao$rotulosTeste

cat("\n--- Preparacao: treino no Lote 1, teste no Lote 2 ---\n")
cat("Distribuicao das classes no treino:\n")
print(table(rotulosTreinamento))
cat("Distribuicao das classes no teste:\n")
print(table(rotulosTeste))
cat("Resumo de outliers no treino (antes e depois da remocao):\n")
print(preparacao$resumoOutliers, row.names = FALSE)
cat("Total de amostras removidas:", sum(preparacao$resumoOutliers$Removidas), "\n")
cat("Atributos constantes removidos:\n")
print(preparacao$atributosConstantes)
cat("Atributos removidos por correlacao acima de 0.95 em modulo:\n")
print(preparacao$atributosCorrelacionados)
cat("Atributos restantes:", ncol(dadosTreinamento), "\n")
cat("Resumo normalizado do treino (primeiros atributos):\n")
print(summary(dadosTreinamento[, seq_len(min(4, ncol(dadosTreinamento))), drop = FALSE]))
cat("Resumo normalizado do teste (primeiros atributos):\n")
print(summary(dadosTeste[, seq_len(min(4, ncol(dadosTeste))), drop = FALSE]))

# 3.6. PCA: resumo textual do deslocamento temporal.
# Ajustar eixos, medias e escalas exclusivamente no Lote 1 e projetar os demais.
# Esta PCA nao altera os dados preparados para os futuros classificadores.
desviosPCA <- vapply(datasets[["batch1"]][, atributos, drop = FALSE], sd, numeric(1))
atributosPCA <- atributos[desviosPCA > 0]
pcaParametros <- prcomp(datasets[["batch1"]][, atributosPCA, drop = FALSE],
                       center = TRUE, scale. = TRUE)
projecoes <- predict(pcaParametros, newdata = dados[, atributosPCA, drop = FALSE])
dadosPCA <- data.frame(Lote = factor(dados$BATCH, levels = lotes),
                       Classe = dados$CLASS,
                       PC1 = projecoes[, 1], PC2 = projecoes[, 2])
varianciaPCA <- 100 * pcaParametros$sdev^2 / sum(pcaParametros$sdev^2)

resumoPCA <- do.call(rbind, lapply(lotes, function(b) {
  projecaoLote <- dadosPCA[dadosPCA$Lote == b, ]
  data.frame(Lote = b, MediaPC1 = mean(projecaoLote$PC1),
             DesvioPC1 = sd(projecaoLote$PC1),
             MediaPC2 = mean(projecaoLote$PC2),
             DesvioPC2 = sd(projecaoLote$PC2))
}))

cat("\n--- Resumo da PCA (referencia: Lote 1) ---\n")
cat(sprintf("PC1 explica %.2f%% e PC2 explica %.2f%% da variancia do Lote 1.\n",
            varianciaPCA[1], varianciaPCA[2]))
cat(sprintf("Juntos, os dois eixos representam %.2f%% da variancia do Lote 1.\n",
            sum(varianciaPCA[1:2])))
cat("Medias e desvios das projecoes de cada lote nesses mesmos eixos:\n")
print(resumoPCA, digits = 4, row.names = FALSE)


################################################################################
# 4. TREINAMENTO                                                                # 
################################################################################
numeroCores = detectCores(logical = FALSE)
clusters = makePSOCKcluster(numeroCores)
registerDoParallel(clusters)

modelLookup("mlp")
modelLookup("rf")

paramsTreinamento = trainControl(
  method = "cv",
  number = 10,
  summaryFunction = multiClassSummary,
  classProbs = TRUE
)

#Experimento de referência
#TODO

#Treinamento por janela expandida
resultadosMlpJanExp <- list()
resultadosRfJanExp <- list()

print("Treinamento por janela expandida")
for (i in 1:9){
  print(sprintf("Iteracao %d",i))
  dadosJanExp = prepararDados(1:i, i+1)
  #Usar metrica Mean_F1 se tiver necessidade de equilibrar precisao e recall, Mean_Sensitivity se foco for recall
  set.seed(123)
  tic("MLP")
  mlp.modelo = train(
    dadosJanExp$dadosTreinamento,
    dadosJanExp$rotulosTreinamento,
    trControl = paramsTreinamento,
    tuneLength = 10,
    method = "mlp",
    metric = "Mean_Sensitivity",
    maxit = 500
  )
  toc()
  
  set.seed(123)
  tic("RF")
  rf.modelo = train(
    dadosJanExp$dadosTreinamento,
    dadosJanExp$rotulosTreinamento,
    trControl = paramsTreinamento,
    tuneLength = 10,
    method = "rf",
    metric = "Mean_Sensitivity",
    ntree = 500
  )
  toc()

  mlp.predicao = predict(mlp.modelo, dadosJanExp$dadosTeste)
  rf.predicao = predict(rf.modelo, dadosJanExp$dadosTeste)
  
  matrizConfMlp = confusionMatrix(
    mlp.predicao, dadosJanExp$rotulosTeste
  )
  
  matrizConfRf = confusionMatrix(
    rf.predicao, dadosJanExp$rotulosTeste
  )
  
  resultadosMlpJanExp[[i]] = list(
    iteracao = i,
    matConf = matrizConfMlp,
    modelo = mlp.modelo
  )
  
  resultadosRfJanExp[[i]] = list(
    iteracao = i,
    matConf = matrizConfRf,
    modelo = rf.modelo
  )
  print("")
}
print("Fim do treinamento por janela expandida")

#Treinamento por janela deslizante
resultadosMlpJanDesl <- list()
resultadosRfJanDesl <- list()

print("Treinamento por janela deslizante")
for (i in 1:9){
  print(sprintf("Iteracao %d",i))
  dadosJanDesl = prepararDados(i, i+1)
  #Usar metrica Mean_F1 se tiver necessidade de equilibrar precisao e recall, Mean_Sensitivity se foco for recall
  set.seed(123)
  tic("MLP")
  mlp.modelo = train(
    dadosJanDesl$dadosTreinamento,
    dadosJanDesl$rotulosTreinamento,
    trControl = paramsTreinamento,
    tuneLength = 10,
    method = "mlp",
    metric = "Mean_Sensitivity",
    maxit = 500
  )
  toc()
  
  set.seed(123)
  tic("RF")
  rf.modelo = train(
    dadosJanDesl$dadosTreinamento,
    dadosJanDesl$rotulosTreinamento,
    trControl = paramsTreinamento,
    tuneLength = 10,
    method = "rf",
    metric = "Mean_Sensitivity",
    ntree = 500
  )
  toc()
  
  mlp.predicao = predict(mlp.modelo, dadosJanDesl$dadosTeste)
  rf.predicao = predict(rf.modelo, dadosJanDesl$dadosTeste)
  
  matrizConfMlp = confusionMatrix(
    mlp.predicao, dadosJanDesl$rotulosTeste
  )
  
  matrizConfRf = confusionMatrix(
    rf.predicao, dadosJanDesl$rotulosTeste
  )
  
  resultadosMlpJanDesl[[i]] = list(
    iteracao = i,
    matConf = matrizConfMlp,
    modelo = mlp.modelo
  )
  
  resultadosRfJanDesl[[i]] = list(
    iteracao = i,
    matConf = matrizConfRf,
    modelo = rf.modelo
  )
  print("")
}
print("Fim do treinamento por janela deslizante")

stopCluster(clusters)
registerDoSEQ()