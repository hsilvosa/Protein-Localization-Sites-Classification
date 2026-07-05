

#Grupo 13 (XOVES) B

# ----------------------------------------------------------------------------------------------
# Script de Prueba de las funcines realizadas en "parte1_funciones".
# Sobre la base de datos mencionar que, debido al muy pequeño numero de datos que contienen
# tres clases (omL, imS y imL),  se han eliminado. Tambien se han suprimido un atributo
# de tipo binario (chg) que causaba una incorrecta interpretacion. Por eso se usara
# "ecoli copy.data"
#
# Para el desarrollo de estas pruebas, se sigue el modelo dado en "Codigo pruebas parte 1", 
# ********IMPORTANTE********* mencionar que en ese codigo de pruebas es necesario, en la primera, segunda y tercera 
# llamada a la funcion trainClassANN, introducir los datasets de forma transpuesta (con ')
#
# Este es un codigo meramente de ejecucion y prueba, la interpretacion de los resultados, graficas y conclusiones
# iran en la memoria.
# ----------------------------------------------------------------------------------------------

#Última modificación martes 11 de abril 2023, 20:46




include("parte1_funciones.jl")

# ----------------------------------------------------------------------------------------------
# ------------------------------------- Practica 2 ---------------------------------------------
# ----------------------------------------------------------------------------------------------
#Usando datos como prueba de la base ecoli modificada (sin esas tres clases)
ecolinoprocesado = readdlm(joinpath(@__DIR__, "..", "data", "ecoli copy.data"));
ecoli = ecolinoprocesado[:, 2:9];
ecoli = ecoli[:, setdiff(1:end, (4))];
inputs = convert(Array{Float32,2}, (ecoli[:,1:6]));

targets = convert(Array, ecoli[:,7]);
classes = unique(targets);

targetsHot = oneHotEncoding(targets, classes);



topology = [4, 3]; # Dos capas ocultas con 4 neuronas la primera y 3 la segunda
learningRate = 0.01; # Tasa de aprendizaje
numMaxEpochs = 1000;

# Comprobamos que las funciones de normalizar funcionan correctamente
# Normalizacion entre maximo y minimo
newInputs = normalizeMinMax(inputs);
@assert(all(minimum(newInputs, dims=1) .== 0));
@assert(all(maximum(newInputs, dims=1) .== 1));
# Normalizacion de media 0. en este caso, debido a redondeos, la media y desviacion tipica de cada variable no van a dar exactamente 0 y 1 respectivamente. Por eso las comprobaciones se hacen de esta manera
newInputs = normalizeZeroMean(inputs);
@assert(all(abs.(mean(newInputs, dims=1))    .<= 1e-4));
@assert(all(abs.(std( newInputs, dims=1)).-1 .<= 1e-4));

# Finalmente, normalizamos las entradas entre maximo y minimo:
normalizeMinMax!(inputs);
# Y creamos y entrenamos la RNA con los parametros dados (como se menciona en parte1_funciones, se cambia el nombre de esta funcion para evitar ambiguedades)
# se deben intruducir de forma transpuesta (con ')
(ann, trainingLosses) = trainClassANN1(topology, (inputs', targetsHot'), maxEpochs=numMaxEpochs, learningRate=learningRate);

# Una vez entrenada, le pasamos las entradas traspuestas, y trasponemos las salidas para tener cada patron en una fila
outputs = ann(inputs')';

# Para calcular la precision, pasamos las salidas con los datos en las filas
trainingAccuracy = accuracy(outputs, targetsHot);

println("Accuracy: ", 100*trainingAccuracy, " %");


###########################################
##########################################

include("parte1_funciones.jl")

#cargamos los datos
ecolinoprocesado = readdlm(joinpath(@__DIR__, "..", "data", "ecoli copy.data"));
ecoli = ecolinoprocesado[:, 2:9];
ecoli = ecoli[:, setdiff(1:end, (4))];
inputs = convert(Array{Float32,2}, (ecoli[:,1:6]));

targets = convert(Array, ecoli[:,7]);
classes = unique(targets);

targetsHot = oneHotEncoding(targets, classes);

topology = [10, 5]; # Dos capas ocultas con 10 neuronas la primera y 5 la segunda
learningRate = 0.01; # Tasa de aprendizaje
numMaxEpochs = 1000; # Numero maximo de ciclos de entrenamiento
validationRatio = 0.2; # Porcentaje de patrones que se usaran para validacion. Puede ser 0
testRatio = 0.2; # Porcentaje de patrones que se usaran para test. Puede ser 0
maxEpochsVal = 30; # Numero de ciclos en los que si no se mejora el loss en el conjunto de validacion, se para el entrenamiento

#Mencionar que si maxEpochsVal es un valor muy bajo, puede causar que la parada temprana se llame antes de lo previsto


"""
Importante que, aunque la validationRatio o testRatio sea 0, es necesario hacer la separacion por holdOut, y establecer los indicies en el dataset, 
aunque el resultado de esto sea una matrix/array con 0 entradas
"""
(trainingIndices, validationIndices, testIndices) = holdOut(size(inputs,1), validationRatio, testRatio);


# Dividimos los datos
trainingInputs    = inputs[trainingIndices,:];
validationInputs  = inputs[validationIndices,:];
testInputs        = inputs[testIndices,:];
trainingTargets   = targetsHot[trainingIndices,:];
validationTargets = targetsHot[validationIndices,:];
testTargets       = targetsHot[testIndices,:];

# realizamos la normalización 
#  Calculamos los valores de normalizacion solo del conjunto de entrenamiento
normalizationParams = calculateMinMaxNormalizationParameters(trainingInputs);
#  Normalizamos las entradas entre maximo y minimo de forma separada para entrenamiento y test, con los parametros hallados anteriormente
normalizeMinMax!(trainingInputs,   normalizationParams);
normalizeMinMax!(validationInputs, normalizationParams);
normalizeMinMax!(testInputs,       normalizationParams);


# Y creamos y entrenamos la RNA con los parametros dados (es necesario meter los datos transpuestos)
(ann, trainingLosses, validationLosses, testLosses) = trainClassANN(topology, (trainingInputs', trainingTargets');
    validationDataset = (validationInputs', validationTargets'),
    testDataset       = (testInputs',       testTargets'),
    maxEpochs=numMaxEpochs, learningRate=learningRate, maxEpochsVal=maxEpochsVal, showText=true);


# Una vez entrenada, le pasamos los conjuntos de entrenamiento, validation y test para calcular las precisiones
trainingOutputs   = ann(trainingInputs')';

validationOutputs = ann(validationInputs')';
testOutputs       = ann(testInputs')';

# Para calcular las precisiones, pasamos las salidas con los datos en las filas
trainingAccuracy = accuracy(trainingOutputs, trainingTargets);
println("Training accuracy: ", 100*trainingAccuracy, " %");
if !isempty(validationOutputs)
    validationAccuracy = accuracy(validationOutputs, validationTargets);
    println("Validation accuracy: ", 100*validationAccuracy, " %");
end;
if !isempty(testOutputs)
    testAccuracy = accuracy(testOutputs, testTargets);
    println("Test accuracy: ", 100*testAccuracy, " %");
end;


#Graficamos los historiales de losses
using Plots

plot(trainingLosses, lab="Training", c=:black, lw=2)
plot!(validationLosses, lab="Validation", c=:red, ls=:dot)
plot!(testLosses, lab="Test", c=:green, lw=2)

# ----------------------------------------------------------------------------------------------
# ------------------------------------- Practica 4 ---------------------------------------------
# ----------------------------------------------------------------------------------------------
include("parte1_funciones.jl")

#cargamos los datos
ecolinoprocesado = readdlm(joinpath(@__DIR__, "..", "data", "ecoli copy.data"));
ecoli = ecolinoprocesado[:, 2:9];
ecoli = ecoli[:, setdiff(1:end, (4))];
inputs = convert(Array{Float32,2}, (ecoli[:,1:6]));

targets = convert(Array, ecoli[:,7]);
classes = unique(targets);

targetsHot = oneHotEncoding(targets, classes);




topology = [4, 3]; # Dos capas ocultas con 5 neuronas la primera y 3 la segunda
learningRate = 0.01; # Tasa de aprendizaje
numMaxEpochs = 1000; # Numero maximo de ciclos de entrenamiento
validationRatio = 0.2; # Porcentaje de patrones que se usaran para validacion
testRatio = 0.2; # Porcentaje de patrones que se usaran para test
maxEpochsVal = 6; # Numero de ciclos en los que si no se mejora el loss en el conjunto de validacion, se para el entrenamiento

# Normalizamos las entradas, a pesar de que algunas se vayan a utilizar para test
normalizeMinMax!(inputs);

(trainingIndices, validationIndices, testIndices) = holdOut(size(inputs,1), validationRatio, testRatio);
# Dividimos los datos
trainingInputs    = inputs[trainingIndices,:];
validationInputs  = inputs[validationIndices,:];
testInputs        = inputs[testIndices,:];
trainingTargets   = targetsHot[trainingIndices,:];
validationTargets = targetsHot[validationIndices,:];
testTargets       = targetsHot[testIndices,:];



# Y creamos y entrenamos la RNA con los parametros dados para probar las mastrices de confusion (es necesario meter los datos transpuestos)
(ann, trainingLosses, validationLosses, testLosses) = trainClassANN(topology, (trainingInputs', trainingTargets');
    validationDataset = (validationInputs', validationTargets'),
    testDataset       = (testInputs',       testTargets'),
    maxEpochs=numMaxEpochs, learningRate=learningRate, maxEpochsVal=maxEpochsVal, showText=true);


println("Results in the training set:")
trainingOutputs = ann(trainingInputs')';
printConfusionMatrix(trainingOutputs, trainingTargets; weighted=true);
println("Results in the validation set:")
validationOutputs = ann(validationInputs')';
printConfusionMatrix(validationOutputs, validationTargets; weighted=true);
println("Results in the test set:")
testOutputs = ann(testInputs')';
printConfusionMatrix(testOutputs, testTargets; weighted=true);


# Esquema one vs all entrenando RRNNAA en este problema muticlase (ecoli) (no es necesario meter los datos transpuestos, se hace dentro de la funcion)
outputs= oneVSall(topology, inputs,
    (trainingInputs, trainingTargets),
    validationDataset = (validationInputs, validationTargets),
    testDataset       = (testInputs,  testTargets);
    maxEpochs=numMaxEpochs, learningRate=learningRate, maxEpochsVal=maxEpochsVal);

# Mostramos las matrices de confusion y las metricas
println("Resultados en el set de training:")
printConfusionMatrix(outputs[trainingIndices,:], trainingTargets; weighted=true);
println("Resultados en el set de validacion:")
printConfusionMatrix(outputs[validationIndices,:], validationTargets; weighted=true);
println("Resultados en el set de test:")
printConfusionMatrix(outputs[testIndices,:], testTargets; weighted=true);
println("Resultados en todo el dataset:")
printConfusionMatrix(outputs, targetsHot; weighted=true);



# ----------------------------------------------------------------------------------------------
# ------------------------------------- Practica 5 ---------------------------------------------
# ----------------------------------------------------------------------------------------------
include("parte1_funciones.jl")

# Fijamos la semilla aleatoria para poder repetir los experimentos
seed!(1);

#cargamos el dataset
ecolinoprocesado = readdlm(joinpath(@__DIR__, "..", "data", "ecoli copy.data"));
ecoli = ecolinoprocesado[:, 2:9];
ecoli = ecoli[:, setdiff(1:end, (4))];
inputs = convert(Array{Float32,2}, (ecoli[:,1:6]));

targets = convert(Array, ecoli[:,7]);
classes = unique(targets);

targetsHot = oneHotEncoding(targets, classes);


# Parametros principales de la RNA y del proceso de entrenamiento
topology = [10, 6]; # Dos capas ocultas con 10 neuronas la primera y 6 la segunda
learningRate = 0.01; # Tasa de aprendizaje
maxEpochs = 1000; # Numero maximo de ciclos de entrenamiento
numFolds = 10;
validationRatio = 0.2; # Porcentaje de patrones que se usaran para validacion. Puede ser 0, para no usar validacion
maxEpochsVal = 6; # Numero de ciclos en los que si no se mejora el loss en el conjunto de validacion, se para el entrenamiento
numRepetitionsANNTraining = 50; # Numero de veces que se va a entrenar la RNA para cada fold por el hecho de ser no determinístico el entrenamiento



# Podemos calcular los indices de la validacion cruzada estratificada a partir del vector de salidas deseadas sin codificar, de esta manera:
# crossValidationIndices = crossvalidation(targets, numFolds);
# o una vez codificado:

crossValidationIndices = crossvalidation(targetsHot, numFolds);
# Normalizamos las entradas, a pesar de que algunas se vayan a utilizar para test
normalizeMinMax!(inputs);

# Y, finalmente, entrenamos haciendo un k-fold (no es necesario meter los datos transpuestos, se hace dentro de la funcion)
trainClassANN(topology, (inputs, targetsHot), crossValidationIndices; maxEpochs=maxEpochs, learningRate=learningRate, maxEpochsVal=maxEpochsVal);


# ----------------------------------------------------------------------------------------------
# ------------------------------------- Practica 6 ---------------------------------------------
# ----------------------------------------------------------------------------------------------
include("parte1_funciones.jl")

# Fijamos la semilla aleatoria para poder repetir los experimentos
seed!(1);

ecolinoprocesado = readdlm(joinpath(@__DIR__, "..", "data", "ecoli copy.data"));
ecoli = ecolinoprocesado[:, 2:9];
ecoli = ecoli[:, setdiff(1:end, (4))];
inputs = convert(Array{Float32,2}, (ecoli[:,1:6]));

targets = convert(Array, ecoli[:,7]);
classes = unique(targets);

targetsHot = oneHotEncoding(targets, classes);




numFolds = 10;

# Parametros principales de la RNA y del proceso de entrenamiento
topology = [4, 3]; # Dos capas ocultas con 4 neuronas la primera y 3 la segunda
learningRate = 0.01; # Tasa de aprendizaje
numMaxEpochs = 1000; # Numero maximo de ciclos de entrenamiento
validationRatio = 0.0; # Porcentaje de patrones que se usaran para validacion. Puede ser 0, para no usar validacion
maxEpochsVal = 6; # Numero de ciclos en los que si no se mejora el loss en el conjunto de validacion, se para el entrenamiento
numRepetitionsANNTraining = 50; # Numero de veces que se va a entrenar la RNA para cada fold por el hecho de ser no determinístico el entrenamiento

# Parametros del SVM
kernel = "rbf";
kernelDegree = 3;
kernelGamma = 2;
C=1;

# Parametros del arbol de decision
maxDepth = 8;

# Parapetros de kNN
numNeighbors = 3;


# Creamos los indices de validacion cruzada
crossValidationIndices = crossvalidation(targets, numFolds)

# Normalizamos las entradas, a pesar de que algunas se vayan a utilizar para test
normalizeMinMax!(inputs);
tar = convert(Vector{Any}, targets); #Para evitar ambiguedades, se convierte targets a Vector{Any}
@assert tar == targets;

# Entrenamos las RR.NN.AA.
modelHyperparameters = Dict();
modelHyperparameters["topology"] = topology;
modelHyperparameters["learningRate"] = learningRate;
modelHyperparameters["validationRatio"] = validationRatio;
modelHyperparameters["numExecutions"] = numRepetitionsANNTraining;
modelHyperparameters["maxEpochs"] = numMaxEpochs;
modelHyperparameters["maxEpochsVal"] = maxEpochsVal;
#(no es necesario meter los datos transpuestos, se hace dentro de la funcion)
modelCrossValidation(:ANN, modelHyperparameters, inputs, tar, crossValidationIndices);

# Entrenamos las SVM
modelHyperparameters = Dict();
modelHyperparameters["kernel"] = kernel;
modelHyperparameters["kernelDegree"] = kernelDegree;
modelHyperparameters["kernelGamma"] = kernelGamma;
modelHyperparameters["C"] = C;
modelCrossValidation(:SVM, modelHyperparameters, inputs, tar, crossValidationIndices);




# Entrenamos los arboles de decision
modelCrossValidation(:DecisionTree, Dict("maxDepth" => maxDepth), inputs, tar, crossValidationIndices);

# Entrenamos los kNN
modelCrossValidation(:kNN, Dict("numNeighbors" => numNeighbors), inputs, tar, crossValidationIndices);