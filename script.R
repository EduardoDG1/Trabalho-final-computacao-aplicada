library(caret)
library(corrplot)
library(ggplot2)
library(MLmetrics)
library(doParallel)
library(tictoc)

rm(list=ls())

set.seed(123)

# FALSE: uma configuracao fixa por modelo, sem validacao cruzada nem tuning.
# TRUE: busca de hiperparametros com validacao interna de 10 folds.
usarKFold <- FALSE
retomarProgresso <- TRUE
neuroniosMLPSemFolds <- 5L

# Separar os resultados dos dois experimentos.
diretorioExecucao <- file.path("Resultados", if (usarKFold) "com_folds" else "sem_folds")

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
                         removerOutliers = FALSE) {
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

  # Remover niveis sem amostras somente no treino, apos o filtro de outliers.
  # O teste preserva os seis niveis para avaliar todas as classes.
  rotulosTreinamento <- droplevels(rotulosTreinamento)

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
                           removerOutliers = FALSE)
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
clusters <- NULL
if (usarKFold) {
  numeroCores <- detectCores(logical = FALSE)
  if (is.na(numeroCores)) numeroCores <- 1L
  clusters <- makePSOCKcluster(numeroCores)
  registerDoParallel(clusters)
} else {
  registerDoSEQ()
}

iteracoesExpandida <- 1:9
iteracoesDeslizante <- 1:9
quantidadeConfiguracoes <- 10
iteracoesMLP <- 500
arvoresRF <- 500

modelLookup("mlp")
modelLookup("rf")

paramsTreinamento <- if (usarKFold) {
  trainControl(method = "cv", number = 10, summaryFunction = multiClassSummary,
               classProbs = TRUE, allowParallel = TRUE)
} else {
  trainControl(method = "none", classProbs = FALSE, allowParallel = FALSE)
}

configuracaoTreino <- list(
  versao = 1L, usarKFold = usarKFold, semente = 123L,
  folds = if (usarKFold) 10L else 0L,
  configuracoes = if (usarKFold) quantidadeConfiguracoes else 1L,
  iteracoesMLP = iteracoesMLP, arvoresRF = arvoresRF,
  neuroniosMLPSemFolds = neuroniosMLPSemFolds,
  versaoR = as.character(getRversion()),
  versoesPacotes = vapply(c("caret", "RSNNS", "randomForest"),
                          function(pacote) as.character(packageVersion(pacote)), character(1))
)
dir.create(diretorioExecucao, recursive = TRUE, showWarnings = FALSE)
saveRDS(configuracaoTreino, file.path(diretorioExecucao, "configuracao.rds"))

# Assinar dados e configuracoes evita reutilizar resultados incompativeis.
assinarObjeto <- function(objeto) {
  temporario <- tempfile(fileext = ".rds")
  on.exit(unlink(temporario), add = TRUE)
  saveRDS(objeto, temporario, compress = FALSE)
  unname(tools::md5sum(temporario))
}

salvarCheckpoint <- function(objeto, arquivo) {
  dir.create(dirname(arquivo), recursive = TRUE, showWarnings = FALSE)
  temporario <- tempfile(pattern = "checkpoint_", tmpdir = dirname(arquivo))
  on.exit(unlink(temporario), add = TRUE)
  saveRDS(objeto, temporario)
  # Um arquivo novo so aparece com seu nome definitivo depois de ser gravado.
  gravado <- if (file.exists(arquivo)) {
    file.copy(temporario, arquivo, overwrite = TRUE)
  } else {
    file.rename(temporario, arquivo)
  }
  if (!gravado) stop("Nao foi possivel salvar o progresso em: ", arquivo)
}

lerCheckpoint <- function(arquivo, assinatura) {
  if (!retomarProgresso || !file.exists(arquivo)) return(NULL)
  objeto <- tryCatch(readRDS(arquivo), error = function(e) {
    warning("Checkpoint ilegivel; etapa sera refeita: ", arquivo)
    NULL
  })
  if (is.list(objeto) && identical(objeto$assinatura, assinatura)) objeto else NULL
}

treinarOuCarregar <- function(preparados, metodo, estrategia, lotesTreinamento) {
  grade <- if (!usarKFold) {
    if (metodo == "mlp") data.frame(size = neuroniosMLPSemFolds) else
      data.frame(mtry = max(1L, floor(sqrt(ncol(preparados$dadosTreinamento)))))
  } else NULL
  assinatura <- assinarObjeto(list(
    configuracao = configuracaoTreino, metodo = metodo, grade = grade,
    x = preparados$dadosTreinamento, y = preparados$rotulosTreinamento,
    normalizacao = preparados$normalizacaoParametros,
    atributos = preparados$atributosSelecionados
  ))
  arquivo <- file.path(diretorioExecucao, "checkpoints", estrategia,
                       paste0(metodo, "_treino_", max(lotesTreinamento), "_", assinatura, ".rds"))
  salvo <- lerCheckpoint(arquivo, assinatura)
  if (!is.null(salvo) && inherits(salvo$modelo, "train")) {
    cat("Retomando modelo:", estrategia, metodo, "treino", paste(lotesTreinamento, collapse = "+"), "\n")
    return(salvo$modelo)
  }

  argumentos <- list(
    x = preparados$dadosTreinamento, y = preparados$rotulosTreinamento,
    trControl = paramsTreinamento, method = metodo,
    metric = if (usarKFold) "Mean_Sensitivity" else "Accuracy"
  )
  if (usarKFold) argumentos$tuneLength <- quantidadeConfiguracoes else
    argumentos$tuneGrid <- grade
  if (metodo == "mlp") argumentos$maxit <- iteracoesMLP else argumentos$ntree <- arvoresRF
  set.seed(123)
  tic(paste(estrategia, toupper(metodo), "treino", max(lotesTreinamento)))
  modelo <- do.call(caret::train, argumentos)
  toc()
  attr(modelo, "assinaturaCheckpoint") <- assinatura
  salvarCheckpoint(list(
    assinatura = assinatura, modelo = modelo, configuracao = configuracaoTreino,
    lotesTreinamento = lotesTreinamento,
    normalizacao = preparados$normalizacaoParametros,
    atributos = preparados$atributosSelecionados,
    atributosConstantes = preparados$atributosConstantes
  ), arquivo)
  cat("Modelo salvo:", arquivo, "\n")
  modelo
}

avaliarOuCarregar <- function(modelo, dadosTeste, rotulosTeste, nomeModelo,
                              loteTeste, lotesTreinamento, estrategia) {
  sementePredicao <- 123L
  assinatura <- assinarObjeto(list(
    modelo = attr(modelo, "assinaturaCheckpoint"), x = dadosTeste, y = rotulosTeste,
    metricas = deparse(body(extrairMetricas)), sementePredicao = sementePredicao
  ))
  arquivo <- file.path(diretorioExecucao, "checkpoints", estrategia,
                       paste0(nomeModelo, "_teste_", loteTeste, "_", assinatura, ".rds"))
  resultado <- lerCheckpoint(arquivo, assinatura)
  if (is.null(resultado) || !inherits(resultado$matConf, "confusionMatrix")) {
    # A RF pode desempatar votos aleatoriamente, inclusive ao prever.
    set.seed(sementePredicao)
    predicao <- factor(as.character(predict(modelo, dadosTeste)), levels = levels(rotulosTeste))
    stopifnot(!anyNA(predicao), length(predicao) == length(rotulosTeste))
    matriz <- confusionMatrix(predicao, rotulosTeste)
    resultado <- list(
      assinatura = assinatura, iteracao = loteTeste - 1L,
      predicao = predicao, matConf = matriz,
      metricas = extrairMetricas(matriz, nomeModelo, loteTeste, lotesTreinamento, estrategia)
    )
    # Avaliacoes nao duplicam o modelo nos arquivos de progresso.
    salvarCheckpoint(resultado, arquivo)
    cat("Avaliacao salva:", estrategia, nomeModelo, "lote", loteTeste, "\n")
  } else {
    cat("Retomando avaliacao:", estrategia, nomeModelo, "lote", loteTeste, "\n")
  }
  resultado$modelo <- modelo
  resultado
}

# Encerrar os workers mesmo se algum treinamento falhar.
tryCatch({

#Experimento de referência
# Ajustar o pre-processamento e os dois modelos uma unica vez no Lote 1.
# Nos lotes futuros, apenas aplicar as transformacoes e realizar predicoes.
print("Experimento de referencia: treino fixo no Lote 1")
preparacaoReferencia <- prepararDados(1, 2)

mlp.referencia <- treinarOuCarregar(preparacaoReferencia, "mlp", "Referencia", 1L)
rf.referencia <- treinarOuCarregar(preparacaoReferencia, "rf", "Referencia", 1L)

resultadosMlpReferencia <- vector("list", 9)
resultadosRfReferencia <- vector("list", 9)
metricasReferencia <- list()
niveisReferencia <- levels(preparacaoReferencia$rotulosTeste)
atributosNormalizacaoReferencia <- setdiff(
  atributos, preparacaoReferencia$atributosConstantes
)

# Medias macro calculadas sobre as classes presentes no lote de teste.
# Uma classe presente, mas nunca predita, recebe F1 e sensibilidade iguais a zero.
# Classes sem amostras reais permanecem na matriz, mas nao entram nessas medias.
extrairMetricas <- function(matrizConfusao, modelo, loteTeste,
                            lotesTreinamento = 1L, estrategia = "Referencia") {
  matriz <- as.matrix(matrizConfusao$table)
  verdadeirosPositivos <- diag(matriz)
  amostrasReais <- colSums(matriz)
  amostrasPreditas <- rowSums(matriz)
  presentes <- amostrasReais > 0
  f1 <- 2 * verdadeirosPositivos[presentes] /
    (amostrasReais[presentes] + amostrasPreditas[presentes])
  sensibilidade <- verdadeirosPositivos[presentes] / amostrasReais[presentes]

  data.frame(
    Estrategia = estrategia, Modelo = modelo,
    LotesTreino = paste(lotesTreinamento, collapse = "+"), LoteTeste = loteTeste,
    AmostrasTeste = sum(matriz), ClassesTeste = sum(presentes),
    Acuracia = unname(matrizConfusao$overall["Accuracy"]),
    F1Macro = mean(f1), SensibilidadeMacro = mean(sensibilidade)
  )
}

for (loteTeste in 2:10) {
  cat("Referencia: avaliando Lote", loteTeste, "sem retreinamento\n")
  loteReferencia <- datasets[[paste0("batch", loteTeste)]]
  dadosTesteReferencia <- predict(
    preparacaoReferencia$normalizacaoParametros,
    loteReferencia[, atributosNormalizacaoReferencia, drop = FALSE]
  )
  dadosTesteReferencia <- dadosTesteReferencia[
    , preparacaoReferencia$atributosSelecionados, drop = FALSE
  ]
  rotulosTesteReferencia <- factor(
    make.names(as.character(loteReferencia$CLASS)), levels = niveisReferencia
  )
  iReferencia <- loteTeste - 1L
  resultadosMlpReferencia[[iReferencia]] <- avaliarOuCarregar(
    mlp.referencia, dadosTesteReferencia, rotulosTesteReferencia, "MLP", loteTeste, 1L, "Referencia"
  )
  resultadosRfReferencia[[iReferencia]] <- avaliarOuCarregar(
    rf.referencia, dadosTesteReferencia, rotulosTesteReferencia, "RF", loteTeste, 1L, "Referencia"
  )
  metricasReferencia[[iReferencia]] <- rbind(
    resultadosMlpReferencia[[iReferencia]]$metricas,
    resultadosRfReferencia[[iReferencia]]$metricas
  )
}
metricasReferencia <- do.call(rbind, metricasReferencia)
rownames(metricasReferencia) <- NULL
cat("\n--- Metricas do experimento de referencia ---\n")
print(metricasReferencia, row.names = FALSE)

# Comparar a evolucao das tres metricas, mantendo escala comum entre os modelos.
dadosGraficoReferencia <- do.call(rbind, lapply(
  c("Acuracia", "F1Macro", "SensibilidadeMacro"), function(metrica) {
    data.frame(Modelo = metricasReferencia$Modelo,
               LoteTeste = metricasReferencia$LoteTeste,
               Metrica = metrica, Valor = metricasReferencia[[metrica]])
  }
))
graficoReferencia <- ggplot(
  dadosGraficoReferencia, aes(x = LoteTeste, y = Valor, color = Modelo)
) +
  geom_line(linewidth = 0.8) +
  geom_point(size = 2) +
  facet_wrap(~ Metrica, ncol = 1) +
  scale_x_continuous(breaks = 2:10) +
  scale_y_continuous(limits = c(0, 1), labels = function(x) paste0(100 * x, "%")) +
  labs(title = "Referencia: modelos fixos treinados no Lote 1",
       subtitle = if (usarKFold) "Treino com 10 folds; sem retreinamento nos lotes futuros" else
         "Treino sem folds, com hiperparametros fixos; sem retreinamento",
       x = "Lote de teste", y = "Desempenho", color = "Modelo") +
  theme_minimal()
print(graficoReferencia)

diretorioReferencia <- file.path(diretorioExecucao, "referencia")
dir.create(diretorioReferencia, recursive = TRUE, showWarnings = FALSE)
write.csv(metricasReferencia, file.path(diretorioReferencia, "metricas.csv"),
          row.names = FALSE)
ggsave(file.path(diretorioReferencia, "evolucao_temporal.png"), graficoReferencia,
       width = 9, height = 8, dpi = 300)

#Treinamento por janela expandida
resultadosMlpJanExp <- list()
resultadosRfJanExp <- list()
metricasJanExp <- vector("list", 9)

print("Treinamento por janela expandida")
for (i in iteracoesExpandida){
  print(sprintf("Iteracao %d",i))
  dadosJanExp = prepararDados(1:i, i+1)
  mlp.modelo <- treinarOuCarregar(dadosJanExp, "mlp", "Expandida", 1:i)
  rf.modelo <- treinarOuCarregar(dadosJanExp, "rf", "Expandida", 1:i)
  resultadosMlpJanExp[[i]] <- avaliarOuCarregar(
    mlp.modelo, dadosJanExp$dadosTeste, dadosJanExp$rotulosTeste, "MLP", i + 1L, 1:i, "Expandida"
  )
  resultadosRfJanExp[[i]] <- avaliarOuCarregar(
    rf.modelo, dadosJanExp$dadosTeste, dadosJanExp$rotulosTeste, "RF", i + 1L, 1:i, "Expandida"
  )
  metricasJanExp[[i]] <- rbind(
    resultadosMlpJanExp[[i]]$metricas, resultadosRfJanExp[[i]]$metricas
  )
  print("")
}
metricasJanExp <- do.call(rbind, metricasJanExp)
rownames(metricasJanExp) <- NULL
print("Fim do treinamento por janela expandida")

#Treinamento por janela deslizante
resultadosMlpJanDesl <- list()
resultadosRfJanDesl <- list()
metricasJanDesl <- vector("list", 9)

print("Treinamento por janela deslizante")
for (i in iteracoesDeslizante){
  print(sprintf("Iteracao %d",i))
  dadosJanDesl = prepararDados(i, i+1)
  mlp.modelo <- treinarOuCarregar(dadosJanDesl, "mlp", "Deslizante", i)
  rf.modelo <- treinarOuCarregar(dadosJanDesl, "rf", "Deslizante", i)
  resultadosMlpJanDesl[[i]] <- avaliarOuCarregar(
    mlp.modelo, dadosJanDesl$dadosTeste, dadosJanDesl$rotulosTeste, "MLP", i + 1L, i, "Deslizante"
  )
  resultadosRfJanDesl[[i]] <- avaliarOuCarregar(
    rf.modelo, dadosJanDesl$dadosTeste, dadosJanDesl$rotulosTeste, "RF", i + 1L, i, "Deslizante"
  )
  metricasJanDesl[[i]] <- rbind(
    resultadosMlpJanDesl[[i]]$metricas, resultadosRfJanDesl[[i]]$metricas
  )
  print("")
}
metricasJanDesl <- do.call(rbind, metricasJanDesl)
rownames(metricasJanDesl) <- NULL
print("Fim do treinamento por janela deslizante")

}, finally = {
  if (!is.null(clusters)) stopCluster(clusters)
  registerDoSEQ()
})

################################################################################
# 5. AVALIACAO FINAL E COMPARACAO DAS ESTRATEGIAS                               #
################################################################################
metricasFinais <- rbind(metricasReferencia, metricasJanExp, metricasJanDesl)
rownames(metricasFinais) <- NULL
nomesMetricas <- c("Acuracia", "F1Macro", "SensibilidadeMacro")
valoresMetricas <- as.matrix(metricasFinais[, nomesMetricas])
stopifnot(nrow(metricasFinais) == 54L,
          all(is.finite(valoresMetricas)),
          all(valoresMetricas >= 0 & valoresMetricas <= 1))
cat("\n--- Resultados finais por lote ---\n")
print(metricasFinais, row.names = FALSE)

# Media simples: cada um dos nove lotes tem o mesmo peso neste resumo.
resumoFinal <- aggregate(
  metricasFinais[, nomesMetricas],
  by = metricasFinais[, c("Estrategia", "Modelo")], FUN = mean
)
cat("\n--- Medias das metricas entre os nove lotes ---\n")
print(resumoFinal, row.names = FALSE)

dadosGraficoFinal <- do.call(rbind, lapply(nomesMetricas, function(metrica) {
  data.frame(Estrategia = metricasFinais$Estrategia,
             Modelo = metricasFinais$Modelo, LoteTeste = metricasFinais$LoteTeste,
             Metrica = metrica, Valor = metricasFinais[[metrica]])
}))
dadosGraficoFinal$Estrategia <- factor(
  dadosGraficoFinal$Estrategia, levels = c("Referencia", "Expandida", "Deslizante")
)
graficoComparacao <- ggplot(
  dadosGraficoFinal,
  aes(x = LoteTeste, y = Valor, color = Estrategia, linetype = Estrategia)
) +
  geom_line(linewidth = 0.8) +
  geom_point(size = 1.8) +
  facet_grid(Metrica ~ Modelo) +
  scale_x_continuous(breaks = 2:10) +
  scale_y_continuous(limits = c(0, 1), labels = function(x) paste0(100 * x, "%")) +
  labs(title = "Comparacao temporal das estrategias de treinamento",
       subtitle = if (usarKFold) "Treino com validacao interna de 10 folds" else
         "Treino sem folds, com hiperparametros fixos",
       x = "Lote de teste", y = "Desempenho", color = "Estrategia", linetype = "Estrategia") +
  theme_minimal() +
  theme(legend.position = "bottom")
print(graficoComparacao)

diretorioFinal <- file.path(diretorioExecucao, "comparacao")
dir.create(diretorioFinal, recursive = TRUE, showWarnings = FALSE)
write.csv(metricasFinais, file.path(diretorioFinal, "metricas_por_lote.csv"), row.names = FALSE)
write.csv(resumoFinal, file.path(diretorioFinal, "medias_por_estrategia.csv"), row.names = FALSE)
ggsave(file.path(diretorioFinal, "comparacao_temporal.png"), graficoComparacao,
       width = 12, height = 9, dpi = 300)

# Guardar as matrizes separadamente dos modelos para consulta posterior.
matrizesFinais <- lapply(list(
  Referencia_MLP = resultadosMlpReferencia, Referencia_RF = resultadosRfReferencia,
  Expandida_MLP = resultadosMlpJanExp, Expandida_RF = resultadosRfJanExp,
  Deslizante_MLP = resultadosMlpJanDesl, Deslizante_RF = resultadosRfJanDesl
), function(resultados) {
  setNames(lapply(resultados, function(resultado) resultado$matConf$table),
           paste0("Lote", 2:10))
})
saveRDS(matrizesFinais, file.path(diretorioFinal, "matrizes_confusao.rds"))
cat("\nExperimento completo concluido. Arquivos salvos em", diretorioFinal, "\n")
