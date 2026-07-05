

#Grupo 13 (XOVES) B

# ----------------------------------------------------------------------------------------------
# Codigo para la realizacion de la primera parte de las practicas de aprendizaje automatico 1 
# de GCEI 2022/2023. Este script contiene las funciones (con independencia de los datos) 
# usadas para los boletines 2,3,4,5 y 6, basado en las indicaciones dadas tanto en las esxplicaciones
# en los boletines como en "Guia codigo parte 1".
# ----------------------------------------------------------------------------------------------

#Última modificación martes 11 de abril 2023, 21:35



#
# Aqui al inicio se importan algunas librerias que podrian o no usarse para la realizacion del codigo, 
# igualmente en cada boletin o funcion que lo necesite se hara otra importacion a alguna libreria.
#
using Random;
using Statistics;
using FileIO;
using DelimitedFiles;



# ----------------------------------------------------------------------------------------------
# ------------------------------------- Practica 2 ---------------------------------------------
# ----------------------------------------------------------------------------------------------

# Importaciones de la libreria Flux, para la creacion de modelos, calcular perdidas y entrenamiento.

using Flux;
using Flux:params;
using Flux:train!;
using Flux:crossentropy;


# -------------------------------------------------------------------------
# Funciones para codificar entradas y salidas
# -------------------------------------------------------------------------

function oneHotEncoding(feature::AbstractArray{<:Any,1}, classes::AbstractArray{<:Any,1})
    """
    Funcion que recibe dos parametros "feature" y "classes", el primero tiene los valores para cada patron,
    mientras el segundo tiene las clases categoricas.
    
    Lo que hace la funcion es una codificacion de "feature", dependiendo del número de clases.
    """
    num_classes = length(classes);
    # Si solo hay dos clases, se devuelve una matriz con una columna
    if num_classes == 2
        onehot = reshape(feature .== classes[1], length(feature), 1);

    # Si hay mas de dos clases se devuelve una matriz con una columna por clase
    else
        onehot = falses(length(feature), num_classes);
        for i in 1:num_classes
            onehot[:, i] .= (feature .== classes[i]);
        end;
    end;
    return onehot;
end;


#Con solo "feature", funcion que llama a la anterior, cambiando clases por "unique(feature)". Si no es especifican las clases,se toman de la propia variable
oneHotEncoding(feature::AbstractArray{<:Any,1}) = oneHotEncoding(feature, unique(feature)); 

#  En este caso, el propio vector ya está codificado, por lo que simplemente lo convertimos a una matriz columna
oneHotEncoding(feature::AbstractArray{Bool,1}) = feature;



# -------------------------------------------------------------------------
# Funciones para calcular los parametros de normalizacion según la forma que se prefiera
# -------------------------------------------------------------------------

function calculateMinMaxNormalizationParameters(dataset::AbstractArray{<:Real, 2})
    minValues = minimum(dataset, dims=1);
    maxValues = maximum(dataset, dims=1);
    return (maxValues, minValues);
end;

function calculateZeroMeanNormalizationParameters(dataset::AbstractArray{<:Real,2})
    avgValues = mean(dataset, dims=1);
    stdValues = std(dataset, dims=1);
    return (avgValues, stdValues);
end;

# -------------------------------------------------------------------------
# 4 versiones de la funcion para normalizar entre 0 y 1:
#  - Nos dan los parametros de normalizacion, y se quiere modificar el array de entradas (el nombre de la funcion acaba en '!')
#  - No nos dan los parametros de normalizacion, y se quiere modificar el array de entradas (el nombre de la funcion acaba en '!')
#  - Nos dan los parametros de normalizacion, y no se quiere modificar el array de entradas (se crea uno nuevo)
#  - No nos dan los parametros de normalizacion, y no se quiere modificar el array de entradas (se crea uno nuevo)
# -------------------------------------------------------------------------

function normalizeMinMax!(dataset::AbstractArray{<:Real,2}, normalizationParameters::NTuple{2,AbstractArray{<:Real,2}})
    mins, maxs = normalizationParameters;
    for j = 1:size(dataset, 2)
        for i = 1:size(dataset, 1)
            dataset[i, j] = (dataset[i, j] - mins[1, j]) / (maxs[1, j] - mins[1, j]);
        end;
    end;
    return dataset;
end;


normalizeMinMax!(dataset::AbstractArray{<:Real,2}) = normalizeMinMax!(dataset, calculateMinMaxNormalizationParameters(dataset));


function normalizeMinMax(dataset::AbstractArray{<:Real,2}, normalizationParameters::NTuple{2,AbstractArray{<:Real,2}})
    data_copy = copy(dataset);
    return normalizeMinMax!(data_copy, (normalizationParameters));
end;

normalizeMinMax(dataset::AbstractArray{<:Real,2}) = normalizeMinMax!(copy(dataset), calculateMinMaxNormalizationParameters(dataset));
    



# -------------------------------------------------------------------------
# 4 versiones similares de la funcion para normalizar de media 0:
#  - Nos dan los parametros de normalizacion, y se quiere modificar el array de entradas (el nombre de la funcion acaba en '!')
#  - No nos dan los parametros de normalizacion, y se quiere modificar el array de entradas (el nombre de la funcion acaba en '!')
#  - Nos dan los parametros de normalizacion, y no se quiere modificar el array de entradas (se crea uno nuevo)
#  - No nos dan los parametros de normalizacion, y no se quiere modificar el array de entradas (se crea uno nuevo)
# -------------------------------------------------------------------------

function normalizeZeroMean!(dataset::AbstractArray{<:Real,2}, normalizationParameters::NTuple{2, AbstractArray{<:Real,2}})
    min_vals, max_vals = normalizationParameters;
    for j = 1:size(dataset, 2)
        dataset[:, j] = (dataset[:, j] .- mean(dataset[:, j])) ./ std(dataset[:, j]);
    end;
    return dataset;
end;


normalizeZeroMean!(dataset::AbstractArray{<:Real,2}) = normalizeZeroMean!(dataset, calculateMinMaxNormaliationParameters(dataset));


function normalizeZeroMean(dataset::AbstractArray{<:Real,2}, normalizationParameters::NTuple{2,AbstractArray{<:Real,2}})
    data_copy = copy(dataset); 
    return normalizeZeroMean!(data_copy, normalizationParameters);
end;

normalizeZeroMean(dataset::AbstractArray{<:Real,2}) = return normalizeZeroMean!(copy(dataset), calculateZeroMeanNormalizationParameters(dataset));


# -------------------------------------------------------------------------
# Funciones auxiliar que permite transformar una matriz de
#  valores reales con las salidas del clasificador o clasificadores
#  en una matriz de valores booleanos con la clase en la que sera clasificada
# -------------------------------------------------------------------------

function classifyOutputs(outputs::AbstractArray{<:Real,2}; threshold::Real=0.5)
    if size(outputs, 2) == 1
        return outputs .>= threshold;
    else
        (_, indicesMaxEachInsistance) = findmax(outputs, dims=2);
        outputClasses = falses(size(outputs));
        outputClasses[indicesMaxEachInsistance] .= true;
        return outputClasses;
    end;
end;


# -------------------------------------------------------------------------
# Funciones para calcular la precision. Cuatro funciones, dependiendo del
# tipo de datos que se introduzcan:
#       -Una primera en la que targets y outputs sean de tipo AbstractArray{Bool,1}
#       -Otra función en la que targets y outputs sean de tipo AbstractArray{Bool,2}
#       -Otra función en la targets sea de tipo AbstractArray{Bool,1} mientras que outputs sea de tipo AbstractArray{<:Real,1}
#       -otra función en la targets sea de tipo AbstractArray{Bool,2} mientras que outputs sea de tipo AbstractArray{<:Real,2}
# -------------------------------------------------------------------------

#La precisión será simplemente el valorpromedio de la comparación de ambos vectores
accuracy(outputs::AbstractArray{Bool,1}, targets::AbstractArray{Bool,1}) = mean(outputs .== targets);

function accuracy(outputs::AbstractArray{Bool,2}, targets::AbstractArray{Bool,2})
    """
    En este caso es necesario examinar el número de columnas
    Si sólo tienen una columna, se realizará una llamada a la función anterior tomando como vectores la primera columna de targets y outputs. 
    Si el número de columnas es mayor que 2, será necesario comparar ambas matrices mirando en qué filas no coinciden los valores.
    """
    if (size(targets,2)==1)
        return accuracy(outputs[:,1], targets[:,1]);
    else
        classComparison = targets .== outputs;
        correctClassifications = all(classComparison, dims=2);
        return mean(correctClassifications);
    end;
end;

# Se usa el valor de threshold para calificar de positivo o negativo los valores de outputs, y se llama a la funcion anterior.
accuracy(outputs::AbstractArray{Bool,1}, targets::AbstractArray{<:Real,1}; threshold::Real=0.5) = accuracy((outputs .>= threshold), targets);


function accuracy(outputs::AbstractArray{<:Real,2}, targets::AbstractArray{Bool,2}; threshold::Real=0.5)
    """
    Tambien es necesario saber el numero de columnas.
    Si tiene una, se hará una llamada a accuracy con los vectores correspondientes a la primera columna de outputs y targets.
    En caso de que no, se hará una llamada a la función classifyOutputs para convertir outputs en una variable de tipo AbstractArray{Bool,2}, y posteriormente hacer
    una llamada a accuracy.
    """
    if size(outputs, 2) == 1;
        return accuracy(outputs[:, 1], targets[:, 1], threshold=threshold);
    else
        outputClasses = classifyOutputs(outputs, threshold=threshold);
        return mean(all(outputClasses[i, :] .== targets[i, :]) for i in 1:size(outputs, 1));
    end;
end;



# -------------------------------------------------------------------------
# Funciones para crear y entrenar una RNA
# -------------------------------------------------------------------------


function buildClassANN(numInputs::Int, topology::AbstractArray{<:Int,1}, numOutputs::Int;
    transferFunctions::AbstractArray{<:Function,1}=fill(relu, length(topology)))
    """
    Funcion que crea una RNA dependiendo del tipo de caso, binario o multiclase
    Recibe tres parametros: numero de Inputs, topologia de capas, y numero de outputs (de esta depende el tipo)
    Devuelve el modelo.
    """
    layers = []; #vector de capas 
    prev_layer = numInputs;
    
    # Se contruyen las capas ocultas con los valores dados por "topology"
    for i in 1:length(topology)
        push!(layers, Dense(prev_layer, topology[i], transferFunctions[i]));
        prev_layer = topology[i];
    end;
    
    # Se añaden las capas de salidas, en caos de ser tipo binario se acaba con 1 capa. Si es multiclase con el numero de clases.
    if numOutputs <= 2
        push!(layers, Dense(prev_layer, 1, σ));
    else
        push!(layers, Dense(prev_layer, numOutputs));
    end;
    
    # Se construye el modelo y se añaden las capas antes creadas
    ann = Chain(layers...);
    if numOutputs >= 2
        ann = Chain(ann, softmax);
    end;
    return ann;
end;



function trainClassANN1(topology,
    dataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,2}};
    transferFunctions::AbstractArray{<:Function,1}=fill(σ, length(topology)),
    maxEpochs::Int=1000, minLoss::Real=0.01, learningRate::Real=0.01)
    """
    Funcion que crea una RNA y la entrena para problemas de clasificacion. Dataset deberia introducirse en llamada como transpuesta, ej. = dataset'
    Devuelve tanto la RNA entrenada como el historico de loss por ciclo.

    Para evitar ambiguedades se ha cambiado el nombre de esta funcion (en boletines posteriores se hacia un llamamiento a esta
    funcion cuando se queria llamar a otra)

    Devuelve la RNA correspondiente al ultimo ciclo de entrenamiento y un vector con el historico de loss.
    """

    numInputs, numTargets = size(dataset[1], 1), size(dataset[2], 1);
    # Crear la RNA con los numeros de inputs y clases
    rn = buildClassANN(numInputs, topology, numTargets);

    #Se establece una funcion de loss segun sea binario o multiclase
    loss(x, y) = numTargets == 1 ? Flux.binarycrossentropy(rn(x), y) : Flux.Losses.crossentropy(rn(x), y);

    #Params del modelo
    ps = params(rn);

    #Optimizador con el learningRate establecido (en caso de no establecerse, valor predeterminado 0.01)
    opt = ADAM(learningRate);

    losses = []; # Se crea un vector donde guardan los datos de losses
    train_loss = loss(dataset[1], dataset[2]); # losses del ciclo 0 de entrenamiento (sin entrenar)

    # Empezamos en el ciclo 0 y con el ciclo de entrenamiento, en el que en cada ciclo se actualiza el loss (y se guarda), y segun el resultado procede
    # o no con el entrenamiento. En caso de que se alcance el maximo de ciclos, se terminaria el proceso.
    numEpoch = 0;
    while (numEpoch<maxEpochs) && (train_loss>minLoss)        
        Flux.train!(loss, ps, [(dataset[1], dataset[2])], opt);
        numEpoch += 1;
        train_loss = loss(dataset[1], dataset[2]);
        push!(losses, train_loss);

    end;

    return rn, losses;
end;

function trainClassANN1(topology, dataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,1}}; 
    transferFunctions::AbstractArray{<:Function,1}=fill(σ, length(topology)), maxEpochs::Int=1000, minLoss::Real=0.01, learningRate::Real=0.01)
    """
    Funcion que recibe un dataset de tipo Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,1}}
    """
    # Convertir el vector de salidas deseadas en una matriz con una columna
    outputs = reshape(dataset[2], :, 1);
    new_dataset = (dataset[1], outputs);

    # Llamar a la función anterior con el nuevo dataset
    return trainClassANN1(topology, new_dataset, transferFunctions=transferFunctions, maxEpochs=maxEpochs, minLoss=minLoss, learningRate=learningRate);
end;



# ----------------------------------------------------------------------------------------------
# ------------------------------------- Practica 3 ---------------------------------------------
# ----------------------------------------------------------------------------------------------


function holdOut(N::Int, P::Real)
    """
    Funcion para conseguir unos indices que seran usados para partir una base en dos subconjuntos de datos.
    """
    idx_all = randperm(N);
    n_test = Int(round(N*P));
    idx_test = idx_all[1:n_test];
    idx_train = idx_all[n_test+1:end];
    return (idx_train, idx_test);
end;

function holdOut(N::Int, Pval::Real, Ptest::Real)
    """
    Mismo objetivo que la funcion anterior solo que para tres subconjuntos de datos. Aclarar que aqui solo se consiguen
    unos indices que luego tendran que ser aplicados a la base de datos.
    """
    # Calcular el número de patrones para cada conjunto
    Nval = Int(round(N * Pval));
    Ntest = Int(round(N * Ptest));

    # Generar índices aleatorios para todos los patrones
    idx = randperm(N);

    # Obtener los índices para cada conjunto
    idx_val = idx[1:Nval];
    idx_test = idx[Nval+1:Nval+Ntest];
    idx_train = idx[Nval+Ntest+1:end];

    return idx_train, idx_val, idx_test;
end;


function trainClassANN(topology::AbstractArray{<:Int,1},
    trainingDataset::  Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,2}};
    validationDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,2}}=(Array{Float32,2}(undef,0,0), falses(0,0)),
    testDataset::      Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,2}}=(Array{Float32,2}(undef,0,0), falses(0,0)),
    transferFunctions::AbstractArray{<:Function,1}=fill(σ, size(topology, 1)),
    maxEpochs::Int=1000, minLoss::Real=0.0, learningRate::Real=0.01, maxEpochsVal::Int=20, showText::Bool=false)
    """
    Funcion modificada de entrenamiento y creacion de RNA, con la principal caracteristica de que se le permite introducir varios conjunto de 
    datos: entrenamiento, validacion (puede no tener), y test (puede no tener). Estos datos deberan introducirse transpuestos (trainingDataset').
    El objetivo de esto es realizar una estrategia temprana si se ha introducido un set de validacion

    Importante que, aunque la validationRatio o testRatio sea 0, es recomendable hacer la separacion por holdOut y establecer los indicies en el dataset, 
    aunque el resultado de esto sea una matrix/array con 0 entradas 0 x numCLass (que al introducirse transpuesto seria numClass x 0), ya que es ese 0 quien
    comprobora si hay conjunto de validacion o test. En resumen, importante el procesamiento de datos antes de llamar a la funcion.

    Esta funcion devuelve, si hay validacion, la RNA con mejor error, si no hay validacion, la correspondiente al ultimo ciclo de entrenamiento. Y 
    tambien devuelve un histórico de los valores de loss obtenidos en los conjuntos de entrenamiento, validación y test.

    """
   
    numInputs, numTargets = size(trainingDataset[1], 1), size(trainingDataset[2], 1);
    # Crear la RNA
    rn = buildClassANN(numInputs, topology, numTargets);


    #Funcion de loss dependiendo de si es binario o multiclase
    loss(x, y) = numTargets == 1 ? Flux.binarycrossentropy(rn(x), y) : Flux.Losses.crossentropy(rn(x), y);

    # Si se ha pasado un conjunto de validación, se usará para hacer early stopping
    if size(validationDataset[1], 2) != 0
        lossVal(x, y) = numTargets == 1 ? Flux.binarycrossentropy(rn(x), y) : Flux.Losses.crossentropy(rn(x), y);
        bestValLoss =  lossVal(validationDataset[1], validationDataset[2]); #loss validacion ciclo 0
        numEpochsValidation = 0;
        bestRn = deepcopy(rn);
    end

    ps = params(rn);

    opt = ADAM(learningRate);

    #Vectores de los historicos
    lossesTrain = [];
    lossesTest = [];
    lossesVal = [];

    trainLoss = loss(trainingDataset[1], trainingDataset[2]); #loss train ciclo 0

    if size(testDataset[1], 2) != 0
        lossTest = loss(testDataset[1], testDataset[2]); # loss test ciclo 0
    end;

    #Se establece el numero de ciclos y empieza el entrenamiento. Sigue el mismo modelo que la funcion anterior, solo que se tiene en cuenta si hay sets de validacion y test.
    #Especialmente de validacion, que se usara para hacer una parada temprana.
    numEpoch = 0;
    while (numEpoch<maxEpochs) && (trainLoss>minLoss)
        
        Flux.train!(loss, ps, [(trainingDataset[1], trainingDataset[2])], opt);
        numEpoch += 1;

        trainLoss = loss(trainingDataset[1], trainingDataset[2]);
        push!(lossesTrain, trainLoss);
        
        if size(testDataset[1], 2) != 0
            lossTest = loss(testDataset[1], testDataset[2]);
            push!(lossesTest, lossTest);
        end;

        # Si se ha pasado un conjunto de validación, se calcula su loss
        if size(validationDataset[1], 2) != 0
            valLoss = lossVal(validationDataset[1], validationDataset[2]);
            push!(lossesVal, valLoss);
            
            # Si el loss de validación mejora, se actualiza el modelo y se resetea el contador de epochs sin mejora
            if valLoss < bestValLoss 
                bestValLoss = valLoss;
                bestRn = deepcopy(rn);
                numEpochsValidation = 0;
            else
                numEpochsValidation += 1;
            end;
            
            # Si se han superado el máximo de épocas sin mejora, se hace early stopping y se devuelve el mejor modelo
            if numEpochsValidation >= maxEpochsVal;
                rn = bestRn;
                break
            end;

        end;
            

    end;


    return rn, lossesTrain, lossesVal, lossesTest;
end;







function trainClassANN(topology::AbstractArray{<:Int,1},
        trainingDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,1}};
        validationDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,1}}=
        (Array{eltype(trainingDataset[1]),1}(undef,0,0), falses(0)),
        testDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,1}}=
        (Array{eltype(trainingDataset[1]),1}(undef,0,0), falses(0)),
        transferFunctions::AbstractArray{<:Function,1}=fill(σ, length(topology)),
        maxEpochs::Int=1000, minLoss::Real=0.0, learningRate::Real=0.01,
        maxEpochsVal::Int=20, showText::Bool=false)
        """
        Si los conjuntos de entrenamiento, validación y test pasados como parámetros son Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,1}}, mismo procedimiento que
        boletin 2
        """

        # Convertir el vector de salidas deseadas en un vector columna
        outputstrain = reshape(trainingDataset[2], :, 1)
        outputsval = reshape(validationDataset[2], :, 1)
        outputstest = reshape(trainingDataset[2], :, 1)
         # Llamar a la función anterior con las salidas deseadas en forma de vector columna
        return trainClassANN(topology, (trainingDataset[1], outputstrain),
                            validationDataset=(validationDataset[1], outputsval),
                            testDataset=(testDataset[1], outputstest),
                            transferFunctions=transferFunctions,
                            maxEpochs=maxEpochs,
                            minLoss=minLoss,
                            learningRate=learningRate,
                            maxEpochsVal=maxEpochsVal,
                            showText=showText)
        
end


# ----------------------------------------------------------------------------------------------
# ------------------------------------- Practica 4.1 ---------------------------------------------
# ----------------------------------------------------------------------------------------------

# -------------------------------------------------------------------------
# Funciones para calcular la matriz de confusion
# y las metricas que se derivan de ella
# -------------------------------------------------------------------------

function confusionMatrix(outputs::AbstractArray{Bool,1}, targets::AbstractArray{Bool,1})

    # Se calculan los TruePositive, TrueNegative, FalsePositive y FalseNegative
    tp = sum(outputs .& targets);
    tn = sum(.!outputs .& .!targets);
    fp = sum(outputs .& .!targets);
    fn = sum(.!outputs .& targets);

    confMatrix = Array{Int64,2}(undef, 2, 2);


    #Se calcula la precision y la tasa de error con la funcion antes definida.
    acc = accuracy(outputs, targets);
    errorRate = 1 - acc;

    #Se calculan las otras metricas teniendo en cuenta los casos excepcionales en los que la metrica es 1.
    sensitivity = (tp == 0 && fn == 0) ? 1 : tp / (tp + fn);
    specificity = (tn == 0 && fp == 0) ? 1 : tn / (tn + fp);

    ppv = (tp == 0 && fp == 0) ? 1 : tp / (tp + fp);
    npv = (tn == 0 && fn == 0) ? 1 : tn / (tn + fn);

    f1 = (sensitivity == 0 && ppv == 0) ? 0 : 2 * (ac * sensitivity) / (ac + sensitivity);

    #Se introducen los valores positivos y negativos en la matriz de confusion.
    confMatrix = [tn fp; fn tp];

    return acc, errorRate, sensitivity, specificity, ppv, npv, f1, confMatrix;

end;

#Se aplica el threshold a outputs y se llama a la funciona nterior
confusionMatrix(outputs::Array{Real,1}, targets::Array{Bool,1}; threshold::Float64=0.5) = confusionMatrix(Array{Bool,1}(outputs.>=threshold), targets);

# -------------------------------------------------------------------------
# Funciones auxiliares para visualizar por pantalla la matriz de confusion
# y las metricas que se derivan de ella
# -------------------------------------------------------------------------
function printConfusionMatrix(outputs::AbstractArray{<:Bool,1}, targets::AbstractArray{Bool,1})

    # Calcular métricas y matriz de confusión
    acc, err_rate, sensitivity, specificity, ppv, npv, f1_score, conf_mat = confusionMatrix(outputs, targets);

    # Imprimir resultados
    println("Accuracy: $(round(acc, digits=4))");
    println("Error rate: $(round(err_rate, digits=4))");
    println("Sensitivity: $(round(sensitivity, digits=4))");
    println("Specificity: $(round(specificity, digits=4))");
    println("Positive Predictive Value: $(round(ppv, digits=4))");
    println("Negative Predictive Value: $(round(npv, digits=4))");
    println("F1 Score: $(round(f1_score, digits=4))");

    # Imprimir la matriz
    println("Matriz de Confusión:");
    for i in 1:2
        for j in 1:2
            print(conf_mat[j, i], " ");
        end
        println();
    end;
end;

function printConfusionMatrix(outputs::AbstractArray{<:Real,1},targets::AbstractArray{Bool,1}; threshold::Real=0.5)
    
    
    # Calcular métricas y matriz de confusión, al hacer esa llamada con outputs::AbstractArray{<:Real,1}, se hace sobre la funcion que acepta esos parametros,
    # y es ahi donde aplica el threshold.
    acc, err_rate, sensitivity, specificity, ppv, npv, f1_score, conf_mat = confusionMatrix(outputs, targets);

    # Imprimir resultados
    println("Accuracy: $(round(acc, digits=4))");
    println("Error rate: $(round(err_rate, digits=4))");
    println("Sensitivity: $(round(sensitivity, digits=4))");
    println("Specificity: $(round(specificity, digits=4))");
    println("Positive Predictive Value: $(round(ppv, digits=4))");
    println("Negative Predictive Value: $(round(npv, digits=4))");
    println("F1 Score: $(round(f1_score, digits=4))");
    
    # Imprimir la matriz
    println("Matriz de Confusión:");
    for i in 1:2
        for j in 1:2
            print(conf_mat[j, i], " ");
        end;
        println();
    end;
end;



# ----------------------------------------------------------------------------------------------
# ------------------------------------- Practica 4.2 ---------------------------------------------
# ----------------------------------------------------------------------------------------------

# -------------------------------------------------------------------------
# Estrategia "uno contra todos"
# -------------------------------------------------------------------------


function oneVSall(topology::AbstractArray{<:Int,1}, inputs::AbstractArray{<:Real,2},
    trainingDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,2}};
    validationDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,2}}=(Array{eltype(trainingDataset[1]),2}(undef,0,0), falses(0,0)),
    testDataset::      Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,2}}=(Array{eltype(trainingDataset[1]),2}(undef,0,0), falses(0,0)),
    transferFunctions::AbstractArray{<:Function,1}=fill(σ, length(topology)),
    maxEpochs::Int=1000, minLoss::Real=0.0, learningRate::Real=0.01, maxEpochsVal::Int=20, showText::Bool=false)
    """
    Con la firma dada en "Guia codigo parte 1", se hace uso de la estrategia "onevsall" para entrenar una RNA, lo que hace es, para
    cada clase que haya, se entrena una RNA binaria que indica la pertenencia o no a esa clase, y se guardan las salidas de esa clase en una matriz, 
    luego, para cada fila de esa matriz, se toma el valor mayor, el que tenga mayor certidumbre de pertenecer a su clase. Ese entrenamiento individual
    se hace llamando a la funcion antes creada.
    Puede tener sets de validacion y test.

    Recibe los dataset sin transponer, se transpone luego en la llamada a la funcion del boletin 3
    Se devuelve una matriz de valores booleanos "outputs" con la clase a la que pertenece cada patron. 
    """
    numInstances, numClasses = size(inputs, 1), size(trainingDataset[2], 2); #Se calculan el numero de instancias y clases
    outputs = Array{Float32,2}(undef, numInstances, numClasses); #Matriz outputs

    #Bucle de entrenamiento de clase individual
    for numClass in 1:numClasses 
        
        local ann;
        #Se hace una llamada a la funcion de entrenamiento antes creada
        ann, = trainClassANN(topology, (trainingInputs', trainingTargets[:,[numClass]]'),
        validationDataset = (validationInputs', validationTargets[:,[numClass]]'),
        testDataset       = (testInputs',       testTargets[:,[numClass]]');
        maxEpochs=numMaxEpochs, learningRate=learningRate, maxEpochsVal=maxEpochsVal, showText = showText);
        
        # Aplicamos la RNA para calcular las salidas para esta clase concreta y las guardamos en la columna correspondiente de la matriz
        outputs[:, numClass] = ann(inputs')';


    end;
    
    # Creamos una matriz de salida binaria con valores verdaderos solo en la posición correspondiente a la clase con mejores resultados
    outputs = softmax(outputs')';
    vmax = maximum(outputs, dims=2);
    outputs = (outputs .== vmax);

    return outputs; 
end;

# -------------------------------------------------------------------------
# Funciones para calcular la matriz de confusion
# y las metricas que se derivan de ella
# -------------------------------------------------------------------------


function confusionMatrix(outputs::AbstractArray{Bool,2}, targets::AbstractArray{Bool,2}; weighted::Bool=true)
    """
    Funcion que, segun el valor (verdadero/falso) de "weighted" calcula las metricas segun el metodo Weighted o el metodo Macro
    """

    # comprobar que el número de columnas de ambas matrices es igual y es distinto de 2
    if size(outputs, 2) != size(targets, 2)
        error("Matrices no válidas")
    elseif size(outputs, 2) == 2
        return confusionMatrix(outputs[:,1], targets[:,1]);
    end;
    
    num_classes = size(outputs, 2);
    
    # Calcular el número de patrones que pertenecen a cada clase
    Numperclass = [sum(targets[:,i]) for i in 1:num_classes];
    
    tp = sum(outputs .& targets, dims=1);
    tn = sum(.!outputs .& .!targets, dims=1);
    fp = sum(outputs .& .!targets, dims=1);
    fn = sum(.!outputs .& targets, dims=1);
    

    # Calcular las métricas ponderadas si se especifica el método weighted
    if weighted
        tp_weighted = sum(tp .* Numperclass) / sum(Numperclass);
        tn_weighted = sum(tn .* Numperclass) / sum(Numperclass);
        fp_weighted = sum(fp .* Numperclass) / sum(Numperclass);
        fn_weighted = sum(fn .* Numperclass) / sum(Numperclass);
        
        accuracy = (tp_weighted + tn_weighted) / (tp_weighted + tn_weighted + fp_weighted + fn_weighted);
        errorRate = 1 - accuracy;
        
        sensitivity = (tp_weighted == 0 && fn_weighted == 0) ? 1 : tp_weighted / (tp_weighted + fn_weighted);
        specificity = (tn_weighted == 0 && fp_weighted == 0) ? 1 : tn_weighted / (tn_weighted + fp_weighted);

        ppv = (tp_weighted == 0 && fp_weighted == 0) ? 1 : tp_weighted / (tp_weighted + fp_weighted);
        npv = (tn_weighted == 0 && fn_weighted == 0) ? 1 : tn_weighted / (tn_weighted + fn_weighted);

        f1 = (sensitivity == 0 && ppv == 0) ? 0 : 2 * tp_weighted / (2 * tp_weighted + fp_weighted + fn_weighted);
        confMatrix = [tn_weighted fp_weighted; fn_weighted tp_weighted];

    # Calcular las métricas sin ponderación (Macro)
    elseif !weighted

        accuracy = zeros(num_classes);
        sensitivity = zeros(num_classes);
        specificity = zeros(num_classes);
        ppv = zeros(num_classes);
        npv = zeros(num_classes);
        f1 = zeros(num_classes);
        
        tpi, tni, fpi, fni = zeros(num_classes), zeros(num_classes), zeros(num_classes), zeros(num_classes);

        for i in 1:num_classes
            tp_i = sum(outputs[:,i] .& targets[:,i]);
            tn_i = sum(.!outputs[:,i] .& .!targets[:,i]);
            fp_i = sum(outputs[:,i] .& .!targets[:,i]);
            fn_i = sum(.!outputs[:,i] .& targets[:,i]);
            
            tpi[i], tni[i], fpi[i], fni[i] = tp_i, tn_i, fp_i, fn_i;
            
            accuracy[i] = (tp_i + tn_i) / (tp_i + tn_i + fn_i + fp_i);
            sensitivity[i] = (tp_i == 0 && fn_i == 0) ? 1 : tp_i / (tp_i + fn_i);
            specificity[i] = (tn_i == 0 && fp_i == 0) ? 1 : tn_i / (tn_i + fp_i);
            ppv[i] = (tp_i == 0 && fp_i == 0) ? 1 : tp_i / (tp_i + fp_i);
            npv[i] = (tn_i == 0 && fn_i == 0) ? 1 : tn_i / (tn_i + fn_i);
            f1[i] = (sensitivity[i] == 0 && ppv[i] == 0) ? 0 : 2 * tp_i / (2 * tp_i + fp_i + fn_i);
        end;
        accuracy = mean(accuracy);
        errorRate = 1 - accuracy;
        sensitivity = mean(sensitivity);
        specificity = mean(specificity);
        ppv = mean(ppv);
        npv = mean(npv);
        f1 = mean(f1);
        confMatrix = [sum(tni) sum(fpi); sum(fni) sum(tpi)];

    end;
    
    return accuracy, errorRate, sensitivity, specificity, ppv, npv, f1, confMatrix;
end;


#En caso de outputs::AbstractArray{<:Real,2}
function confusionMatrix(outputs::AbstractArray{<:Real,2}, targets::AbstractArray{Bool,2}; weighted::Bool=true)
    classified_outputs = classifyOutputs(outputs);
    return confusionMatrix(classified_outputs, targets, weighted=weighted);
end;

#En caso de targets::AbstractArray{<:Any,1}, outputs::AbstractArray{<:Any,1}
function confusionMatrix(targets::AbstractArray{<:Any,1}, outputs::AbstractArray{<:Any,1}; weighted::Bool=true)

    # One-hot encode para targets y outputs
    onehot_targets = oneHotEncoding(targets, unique(targets));
    onehot_outputs = oneHotEncoding(outputs, unique(targets));

    # Llamar a la función confusionMatrix
    return confusionMatrix(onehot_targets, onehot_outputs, weighted=weighted);
end;


# -------------------------------------------------------------------------
# Funciones auxiliares para visualizar por pantalla la matriz de confusion
# y las metricas que se derivan de ella
# -------------------------------------------------------------------------
function printConfusionMatrix(outputs::AbstractArray{<:Bool,2}, targets::AbstractArray{Bool,2}; weighted::Bool=true)

    # Calcular métricas y matriz de confusión
    accuracy, errorRate, sensitivity, specificity, ppv, npv, f1, confMatrix = confusionMatrix(outputs, targets; weighted=weighted);

    # Imprimir resultados
    if weighted
        println("Método Weighted");
    else 
        println("Método Macro");
    end
    println("Accuracy: $(round(accuracy, digits=4))");
    println("Error rate: $(round(errorRate, digits=4))");
    println("Sensitivity: $(round(sensitivity, digits=4))");
    println("Specificity: $(round(specificity, digits=4))");
    println("Positive Predictive Value: $(round(ppv, digits=4))");
    println("Negative Predictive Value: $(round(npv, digits=4))");
    println("F1 Score: $(round(f1, digits=4))");
    println("Matriz de Confusión:");
    for i in 1:2
        for j in 1:2
            print(confMatrix[j, i], " ");
        end;
        println();
    end;
end;

function printConfusionMatrix(outputs::AbstractArray{<:Real,2}, targets::AbstractArray{Bool,2}; weighted::Bool=true)
    # Obtener la matriz de confusión y las métricas de evaluación
    classified_outputs = classifyOutputs(outputs);
    accuracy, errorRate, sensitivity, specificity, ppv, npv, f1, confMatrix = confusionMatrix(classified_outputs, targets;weighted=weighted);

    if weighted
        println("Método Weighted");
    else 
        println("Método Macro");
    end;
    println("Accuracy: $(round(accuracy, digits=4))");
    println("Error rate: $(round(errorRate, digits=4))");
    println("Sensitivity: $(round(sensitivity, digits=4))");
    println("Specificity: $(round(specificity, digits=4))");
    println("Positive Predictive Value: $(round(ppv, digits=4))");
    println("Negative Predictive Value: $(round(npv, digits=4))");
    println("F1 Score: $(round(f1, digits=4))");
    println("Matriz de Confusión:");
    for i in 1:2
        for j in 1:2
            print(confMatrix[j, i], " ");
        end;
        println();
    end;
end;



# ----------------------------------------------------------------------------------------------
# ------------------------------------- Practica 5 ---------------------------------------------
# ----------------------------------------------------------------------------------------------

using Random
using Random:seed!


# -------------------------------------------------------------------------
# Funciones para conseguir los indices de K-Fold Cross Validation.
# Estos indices seran usados luego en los entrenamientos para establecer los conjuntos de datos
# pertenecientes al indicado por el indice.
# -------------------------------------------------------------------------

function crossvalidation(N::Int64, k::Int64)
    indices = repeat(1:k, Int64(ceil(N/k)));
    indices = indices[1:N];
    shuffle!(indices);
    return indices;
end;

function crossvalidation(targets::AbstractArray{<:Bool,2}, k::Int)
    indices = collect(1:size(targets, 1));

    for clase in eachcol(targets)
        # Verificar si la clase tiene al menos k patrones
        num_elementos = sum(clase);
        if num_elementos <= k
            error("En $clase no hay suficientes valores para hacer $k - folds")
        end;

        resultado_cv = crossvalidation(num_elementos, k);
        indices[clase .!= 0] .= resultado_cv;
    end;
    return indices;
end;

function crossvalidation(targets::AbstractArray{<:Any,1}, k::Int)
    targetsHot = oneHotEncoding(targets);
    return crossvalidation(targetsHot, k);
end;



function trainClassANN(topology::AbstractArray{<:Int,1},
                       trainingDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,2}},
                       kFoldIndices::Array{Int64,1};
                       transferFunctions::AbstractArray{<:Function,1}=fill(σ, length(topology)),
                       maxEpochs::Int=1000, minLoss::Real=0.0, learningRate::Real=0.01,
                       numRepetitionsANNTraining::Int=1, validationRatio::Real=0.0,
                       maxEpochsVal::Int=20)

    """
    Funcion que realiza un entrenamiento haciendo uso de la estrategia crossvalidation.
    Es necesario que se introduzcan los indices de KFold, pues seran usados para dividir el conjunto de datos
    en los subindices adecuados.

    Para cada fold, se estableceran los datos pertenecientes a ese fold y se hara un bucle de entramiento con esos datos.
    Se iran mostrando por pantalla las metricas que se han elegido para cada fold.

    Recibe el trainingset sin transponer, es al llamar a la funcion funcion cuando se hace.

    Como en el caso en el que probamos tiene tan pocos folds (10), para simplificar el proceso añadimos unas lineas de codigo donde en cada
    fold, se imprime tambien la matriz de confusion de ese fold. De forma predeterminada estaran comentadas. 
    """
    # Ir creando para guardar metricas

    testAccuracies = Array{Float64,1}(undef, numFolds);
    testPPV =Array{Float64,1}(undef, numFolds);
    testNPV = Array{Float64,1}(undef, numFolds);
    testF1 = Array{Float64,1}(undef, numFolds);

    # Para cada fold, entrenamos
    for numFold in 1:numFolds

        # Dividimos los datos en entrenamiento y test usando los indices de Kfold
        local trainingInputs, testInputs, trainingTargets, testTargets;

        trainingInputs = trainingDataset[1][kFoldIndices.!=numFold,:];
        testInputs = trainingDataset[1][kFoldIndices.==numFold,:];
        trainingTargets = trainingDataset[2][kFoldIndices.!=numFold,:];
        testTargets = trainingDataset[2][kFoldIndices.==numFold,:];

        #Si hay validacion (como es en trainingInputs/targets la divison de kfold ya esta hecha)
        local trainingIndices, ValidationIndices;
        (trainingIndices, validationIndices) = holdOut(size(trainingInputs,1), validationRatio*size(trainingInputs,1)/size(inputs,1));
        validationInputs  = trainingInputs[validationIndices,:];
        validationTargets = trainingTargets[validationIndices,:];

        #Metricas por repticion de entrenamiento
        testAccuraciesRep = Array{Float64,1}(undef,numRepetitionsANNTraining);
        testPPVRep = Array{Float64,1}(undef,numRepetitionsANNTraining);
        testNPVRep = Array{Float64,1}(undef,numRepetitionsANNTraining);
        testF1Rep = Array{Float64,1}(undef,numRepetitionsANNTraining);

        for numTraining in 1:numRepetitionsANNTraining

    
            # Entrenamos la RNA
            local ann;
            ann, = trainClassANN(topology, (trainingInputs', trainingTargets');
            validationDataset = (validationInputs', validationTargets'),
            testDataset       = (testInputs',       testTargets'),
            maxEpochs=maxEpochs, learningRate=learningRate, maxEpochsVal=maxEpochsVal)
 

            # Calculamos las metricas correspondientes con la funcion desarrolladaen la practica anterior
            (acc, _, _, _, PPV, NPV, F1, confM) =
            confusionMatrix(collect(ann(testInputs')'), testTargets);
            # Almacenamos las metricas de este entrenamiento
            testAccuraciesRep[numTraining] = acc;
            testPPVRep[numTraining] = PPV;
            testNPVRep[numTraining] = NPV;
            testF1Rep[numTraining] = F1;
            """
            println("\nMatriz de Confusión en fold $numFold:")
            for i in 1:2
                for j in 1:2
                    print(confM[j, i], " ")
                end
                println( )
            end
            """
        end;

        # Almacenamos las 2 metricas que usamos en este problema
        testAccuracies[numFold] = mean(testAccuraciesRep);
        testPPV[numFold] = mean(testPPVRep);
        testNPV[numFold] = mean(testNPVRep);
        testF1[numFold] = mean(testF1Rep);
        println("Resultado en fold ", numFold, "/", numFolds, " (test) : accuracy: ", round(100*testAccuracies[numFold], digits=2), " %, PPV: ", 
        round(100*testPPV[numFold]; digits=2), " %, NPV: ", round(100*testNPV[numFold]; digits=2)," %, ", 
        " %, F1: ", round(100*testF1[numFold]; digits=2), " %");


       
    end;
    #Imprimimos las medias y std de los resultados generales
    println("\nMedia en test de accuracy en ", numFolds, "-fold crossvalidation: ",
    round(100*mean(testAccuracies); digits=2), ", con std de ",
    round(100*std(testAccuracies); digits=2));

    println("Media en test de PPV en ", numFolds, "-fold crossvalidation: ",
    round(100*mean(testPPV); digits=2), ", con std de ",
    round(100*std(testPPV); digits=2));
    
    println("Media en test de NPV en ", numFolds, "-fold crossvalidation: ",
    round(100*mean(testNPV); digits=2), ", con std de ",
    round(100*std(testNPV); digits=2));

    println("Media en test de F1-score ", numFolds, "-fold crossvalidation: ",
    round(100*mean(testF1);digits=2), ", con std de ", round(100*std(testF1); digits=2));
end




function trainClasANN(topology::AbstractArray{<:Int,1},
    trainingDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,2}},
    kFoldIndices:: Array{Int64,1};
    transferFunctions::AbstractArray{<:Function,1}=fill(σ, length(topology)),
    maxEpochs::Int=1000, minLoss::Real=0.0, learningRate::Real=0.01,
    numRepetitionsANNTraining::Int=1, validationRatio::Real=0.0,
    maxEpochsVal::Int=20)
    """
    Si los conjuntos de entrenamiento, validación y test pasados como parámetros son Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,1}}, mismo procedimiento que
    boletin 3
    """

    # Convertir el vector de salidas deseadas en un vector columna
    outputstrain = reshape(trainingDataset[2], :, 1);

     # Llamar a la función anterior con las salidas deseadas en forma de vector columna
    return trainClassANN(topology, (trainingDataset[1], outputstrain), KFoldIndices=kFoldIndices,
                        transferFunctions=transferFunctions,
                        maxEpochs=maxEpochs,
                        minLoss=minLoss,
                        learningRate=learningRate,
                        maxEpochsVal=maxEpochsVal,
                        )
    
end
    


# ----------------------------------------------------------------------------------------------
# ------------------------------------- Practica 6 ---------------------------------------------
# ----------------------------------------------------------------------------------------------

using ScikitLearn;
@sk_import svm: SVC;
@sk_import tree: DecisionTreeClassifier;
@sk_import neighbors: KNeighborsClassifier;

# -------------------------------------------------------------------------
# Funciones para entrenamiento de modelos con ScikitLearn
# -------------------------------------------------------------------------

function modelCrossValidation(modelType::Symbol, modelHyperparameters::Dict, inputs::Array{<:Real,2}, targets::Array{Any,1}, crossValidationIndices::Array{Int64,1})
    """
    Funcion que segun el tipo de modelo introducido, realiza una validacion cruzada.
    Recibe cuatro parametros: algoritmo a entrenar, matrices de entradas y salidas deseadas ya normalizadas (sin transponer), e indices de crossvalidation

    Como en el caso en el que probamos tiene tan pocos folds (10), para simplificar el proceso añadimos unas lineas de codigo donde en cada
    fold, se imprime tambien la matriz de confusion de ese fold. De forma predeterminada estaran comentadas. 
    """

    if modelType != :ANN && modelType != :SVM && modelType != :DecisionTree && modelType != :kNN
        error("Tipo de modelo no soportado. Tipos válidos: ANN, SVM, DecisionTree, kNN")
    end
    
    #Metricas
    testAccuracies = Array{Float64,1}(undef, numFolds);
    testPPV = Array{Float64,1}(undef, numFolds);
    testNPV = Array{Float64,1}(undef, numFolds);
    testF1 = Array{Float64,1}(undef, numFolds);

    for numFold in 1:numFolds
    

        
        if modelType == :ANN # Red Neuronal Artificial

            #Se establecen los hiperparametros y se hace una llamada a la funcion del boletin 5 (la division de indices se hace dentro la funcion anterior)
            @assert haskey(modelHyperparameters, :"topology") "Falta especificar la topologia de las capas ocultas"
            @assert haskey(modelHyperparameters, :"learningRate") "Falta especificar la tasa de aprendizaje"
            @assert haskey(modelHyperparameters, :"maxEpochs") "Falta especificar el número de ciclos de entrenamiento"
            @assert haskey(modelHyperparameters, :"validationRatio" ) "Porcentaje de patrones que se usaran para validacion. Puede ser 0, para no usar validacion"
            @assert haskey(modelHyperparameters, :"maxEpochsVal") "Falta especificar el numero de ciclos en los que si no se mejora el loss en el conjunto de validacion, se para el entrenamiento"
            @assert haskey(modelHyperparameters, :"numExecutions" ) "Falta especificar el numero de veces que se va a entrenar la RNA para cada fold por el hecho de ser no determinístico el entrenamiento"
            
            topology = modelHyperparameters["topology"]
            maxEpochs = modelHyperparameters["maxEpochs"]
            learningrate = modelHyperparameters["learningRate"]
            maxEpochsVal = modelHyperparameters["maxEpochsVal"]
            numRepetitionsANNTraining = modelHyperparameters["numExecutions"]

            targetsHot = oneHotEncoding(targets) #En RNA, es necesario codificar las clases
            resultados = trainClassANN(topology, (inputs, targetsHot), crossValidationIndices; maxEpochs=maxEpochs, learningRate=learningRate, maxEpochsVal=maxEpochsVal);

            return resultados;
        elseif (modelType==:SVM) || (modelType==:DecisionTree) || (modelType==:kNN)

            
            # División de los datos en k-folds    
            trainingInputs = inputs[crossValidationIndices.!=numFold,:];
            testInputs = inputs[crossValidationIndices.==numFold,:];
            trainingTargets = targets[crossValidationIndices.!=numFold];
            testTargets = targets[crossValidationIndices.==numFold];


            # Entrenamiento y evaluación del modelo correspondiente al tipo especificado

            if modelType == :SVM # Support Vector Machine
                @assert haskey(modelHyperparameters, :"kernel") "Falta especificar el kernel"
                @assert haskey(modelHyperparameters, :"kernelDegree") "Falta especificar el kernelDegree"
                @assert haskey(modelHyperparameters, :"kernelGamma") "Falta especificar la gamma"
                @assert haskey(modelHyperparameters, :"C") "Falta especificar el parámetro de regularización (C)"

                # Crear y entrenar el clasificador SVM
                model = SVC(kernel=modelHyperparameters["kernel"], degree=modelHyperparameters["kernelDegree"], gamma=modelHyperparameters["kernelGamma"], C=modelHyperparameters["C"]);
                
            elseif modelType == :DecisionTree # Decision Tree
                @assert haskey(modelHyperparameters, :"maxDepth") "Falta especificar la profundidad máxima del árbol";
                
                # Crear y entrenar el clasificador de árbol de decisión
                model = DecisionTreeClassifier(max_depth=modelHyperparameters[:"maxDepth"]);

                
            elseif modelType == :kNN # k-Nearest Neighbors
                @assert haskey(modelHyperparameters, :"numNeighbors" ) "Falta especificar el valor de numNeighbors ";
                
                # Crear y entrenar el clasificador k-NN
                model = KNeighborsClassifier(n_neighbors=modelHyperparameters[:"numNeighbors"]);

            end

            # Entrenamos el modelo con el conjunto de entrenamiento
            model = fit!(model, trainingInputs, trainingTargets);
            
            # Pasamos el conjunto de test
            testOutputs = predict(model, testInputs);

            # Calculamos las metricas correspondientes con la funcion desarrollada en la practica anterior
            (acc, _, _, _, PPV, NPV, F1, confM) = confusionMatrix(testOutputs, testTargets);
            testAccuracies[numFold] = acc;
            testF1[numFold] = F1;        
            testPPV[numFold] = PPV;
            testNPV[numFold] = NPV;

            #Se imprimen las metricas de cada fold
            println("Resultado en fold ", numFold, "/", numFolds, " (test) : accuracy: ", round(100*testAccuracies[numFold], digits=2), " %, PPV: ", 
            round(100*testPPV[numFold]; digits=2), " %, NPV: ", round(100*testNPV[numFold]; digits=2)," %, ", 
            " %, F1: ", round(100*testF1[numFold]; digits=2), " %");

            """
            println("Matriz de Confusión:")
            for i in 1:2
                for j in 1:2
                    print(confM[j, i], " ")
                end
                println( )
            end
            
            println("\n")
            """
        end
    
    end
    
    println(modelType,": Media en test de accuracy en ", numFolds, "-fold crossvalidation: ",
    round(100*mean(testAccuracies); digits=2), ", con std de ",
    round(100*std(testAccuracies); digits=2));

    println(modelType,": Media en test de PPV en ", numFolds, "-fold crossvalidation: ",
    round(100*mean(testPPV); digits=2), ", con std de ",
    round(100*std(testPPV); digits=2));
    
    println(modelType,": Media en test de NPV en ", numFolds, "-fold crossvalidation: ",
    round(100*mean(testNPV); digits=2), ", con std de ",
    round(100*std(testNPV); digits=2));

    println(modelType,": Media en test de F1-score ", numFolds, "-fold crossvalidation: ",
    round(100*mean(testF1);digits=2), ", con std de ", round(100*std(testF1); digits=2));

end
    


    
