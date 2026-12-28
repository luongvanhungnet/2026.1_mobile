package vn.edu.gridrestore

import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.Assume.assumeTrue
import org.junit.Assert.assertEquals
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Bundle
import vn.edu.gridrestore.data.BundledModels
import vn.edu.gridrestore.data.Experiments
import java.io.File
import org.json.JSONObject
import vn.edu.gridrestore.inference.Restorer
import vn.edu.gridrestore.inference.TilePlan

/** Opt-in physical performance run, independent of dataset evaluation. */
@RunWith(AndroidJUnit4::class)
class BenchmarkDeviceTest {
    @Test fun benchmarkOnlyWhenExplicitlyRequested() {
        assumeTrue("Timing is opt-in",InstrumentationRegistry.getArguments().getString("runBenchmark")=="true")
        val instrumentation=InstrumentationRegistry.getInstrumentation()
        val context=instrumentation.targetContext
        fun progress(message:String) {
            File(context.filesDir,"device-progress.txt").writeText(message)
            instrumentation.sendStatus(1,Bundle().apply { putString("stream","$message\n") })
        }
        BundledModels.installMissing(context,::progress)
        val input=File(context.filesDir,"input.png")
        val source=if (input.isFile) requireNotNull(BitmapFactory.decodeFile(input.path))
            else context.assets.open("sample-input.png").use { requireNotNull(BitmapFactory.decodeStream(it)) }
        try {
            if (!input.exists()) input.outputStream().use { source.compress(Bitmap.CompressFormat.PNG,100,it) }
            val models = InstrumentationRegistry.getArguments().getString("benchmarkModels", "gridformer")!!.split(",")
            for (name in models) {
                val result = Experiments.benchmark(context.filesDir, source, { progress("$name · $it") }, context, name)
                Experiments.saveBenchmark(context.filesDir, name, result)
                val cpu = result.getJSONArray("cases").getJSONObject(0)
                assertEquals("measured", cpu.getString("status"))
                assertEquals(5, cpu.getInt("warmups"))
                assertEquals(50, cpu.getJSONArray("samplesMs").length())
                val gpu = result.getJSONArray("cases").getJSONObject(1)
                if (gpu.getString("status") == "measured") {
                    assertEquals(5, gpu.getInt("warmups"))
                    assertEquals(50, gpu.getJSONArray("samplesMs").length())
                }
                progress("DONE: $name · GPU ${result.getString("gpuClassification")}")
            }
        } finally { source.recycle() }
    }
    @Test fun saveGridFormerBenchmarkComparison() {
        val arguments = InstrumentationRegistry.getArguments()
        assumeTrue("Image export is opt-in", arguments.getString("saveBenchmarkComparison") == "true")
        val files = InstrumentationRegistry.getInstrumentation().targetContext.filesDir
        val report = JSONObject(Experiments.benchmarkFile(files, "gridformer").readText())
        val input = File(files, "input.png")
        require(Experiments.hash(input) == report.getString("inputPngSha256")) { "Benchmark input changed" }
        val model = File(files, "models/gridformer.tflite")
        require(Experiments.hash(model) == report.getJSONObject("models")
            .getJSONObject("gridformer").getString("sha256")) { "Benchmark model changed" }
        val source = requireNotNull(BitmapFactory.decodeFile(input.path))
        val side = TilePlan.SIZE
        val left = maxOf(0, (source.width - side) / 2)
        val top = maxOf(0, (source.height - side) / 2)
        val tile = Bitmap.createBitmap(source, left, top, minOf(source.width, side), minOf(source.height, side))
        try {
            savePng(tile, File(files, "benchmark-gridformer-before.png"))
            val restored = Restorer(model).use { it.restore(tile) }
            try {
                savePng(restored, File(files, "benchmark-gridformer-after.png"))
            } finally {
                restored.recycle()
            }
        } finally {
            if (tile !== source) tile.recycle()
            source.recycle()
        }
    }

    private fun savePng(bitmap: Bitmap, file: File) {
        file.outputStream().use { check(bitmap.compress(Bitmap.CompressFormat.PNG, 100, it)) }
    }

}
