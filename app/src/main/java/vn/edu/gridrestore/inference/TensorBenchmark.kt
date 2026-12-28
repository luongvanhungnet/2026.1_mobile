package vn.edu.gridrestore.inference

import java.io.File

/** Measures interpreter invocation for benchmark models with one FP32 input and output. */
internal fun benchmarkTensorModel(
    model: File,
    backend: Backend,
    onProgress: (Int, Int) -> Unit,
): BenchmarkResult = TfliteSession(model, backend, 4).use { session ->
    val interpreter = session.interpreter
    require(interpreter.inputTensorCount == 1 && interpreter.outputTensorCount == 1)
    session.requireFloatTensor(true, 0)
    session.requireFloatTensor(false, 0)
    val tensor = interpreter.getInputTensor(0)
    val input = floatBuffer(tensor.numElements())
    val outputElements = interpreter.getOutputTensor(0).numElements()
    val output = floatBuffer(outputElements)
    for (index in 0 until tensor.numElements()) input.putFloat((index % 251) / 250f)
    val description = "${tensor.shape().joinToString("×")} FP32; deterministic ramp [0,1]"
    session.benchmark(description, onProgress, invoke = {
        input.rewind()
        output.clear()
        interpreter.run(input, output)
    }, checkOutput = {
        require((0 until outputElements).all { output.getFloat(it * 4).isFinite() }) {
            "The model produced non-finite output during benchmark warm-up"
        }
    })
}
