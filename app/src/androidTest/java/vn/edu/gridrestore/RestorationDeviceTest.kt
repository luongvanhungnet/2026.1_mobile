package vn.edu.gridrestore

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.SystemClock
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import vn.edu.gridrestore.data.BundledModels
import vn.edu.gridrestore.inference.Restorer

@RunWith(AndroidJUnit4::class)
class RestorationDeviceTest {
    @Test fun measureRainTile() {
        val arguments = InstrumentationRegistry.getArguments()
        assumeTrue("Timing is opt-in", arguments.getString("measureRainTile") == "true")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        BundledModels.installMissing(context)
        val name = arguments.getString("model") ?: "gridformer"
        require(name in BundledModels.names(context))
        val threadCounts = arguments.getString("threads", "4")!!.split(",").map(String::toInt)
        val strength = arguments.getString("strength", "1.0")!!.toFloat()
        val prefix = if (strength == 1f) "rain-$name" else "rain-$name-boost"
        val source = context.assets.open("sample-input.png").use { requireNotNull(BitmapFactory.decodeStream(it)) }
        val samples = JSONArray()
        try {
            for (threads in threadCounts) {
                val start = SystemClock.elapsedRealtime()
                val restorer = Restorer(File(context.filesDir, "models/$name.tflite"), threads = threads)
                val loaded = SystemClock.elapsedRealtime()
                val result = restorer.use { it.restore(source, strength) }
                val finished = SystemClock.elapsedRealtime()
                try {
                    val output = File(context.filesDir, "$prefix-$threads.png")
                    output.outputStream().use { check(result.compress(Bitmap.CompressFormat.PNG, 100, it)) }
                    samples.put(JSONObject().put("threads", threads).put("loadMs", loaded - start)
                        .put("restoreMs", finished - loaded).put("image", output.name))
                    File(context.filesDir, "$prefix-timing.json").writeText(samples.toString(2))
                } finally {
                    result.recycle()
                }
            }
        } finally {
            source.recycle()
        }
    }
}

