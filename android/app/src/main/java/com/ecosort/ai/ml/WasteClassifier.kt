
package com.ecosort.ai.ml

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder

data class ClassificationResult(
    val label: String,
    val confidence: Float,
    val probabilities: Map<String, Float>
)

class WasteClassifier(context: Context) : Closeable {

    companion object {
        private const val MODEL_NAME = "ecosort_float16.tflite"
        private const val LABELS_NAME = "labels.txt"
        private const val IMAGE_SIZE = 224
        private const val NUM_CLASSES = 6
    }

    private val labels: List<String> =
        context.assets.open(LABELS_NAME)
            .bufferedReader()
            .use { it.readLines().filter(String::isNotBlank) }

    private val interpreter: Interpreter

    init {
        require(labels.size == NUM_CLASSES) {
            "Expected 6 labels, found ${labels.size}"
        }

        val modelBytes = context.assets.open(MODEL_NAME).use {
            it.readBytes()
        }

        val modelBuffer = ByteBuffer
            .allocateDirect(modelBytes.size)
            .order(ByteOrder.nativeOrder())

        modelBuffer.put(modelBytes)
        modelBuffer.rewind()

        val options = Interpreter.Options().apply {
            setNumThreads(4)
        }

        interpreter = Interpreter(modelBuffer, options)

        require(
            interpreter.getInputTensor(0).shape()
                .contentEquals(intArrayOf(1, 224, 224, 3))
        ) {
            "Unexpected input tensor shape"
        }

        require(
            interpreter.getOutputTensor(0).shape()
                .contentEquals(intArrayOf(1, 6))
        ) {
            "Unexpected output tensor shape"
        }
    }

    fun classify(bitmap: Bitmap): ClassificationResult {

        require(!bitmap.isRecycled) {
            "Bitmap is recycled"
        }

        val resized = Bitmap.createScaledBitmap(
            bitmap, IMAGE_SIZE, IMAGE_SIZE, true
        )

        try {
            val input = ByteBuffer.allocateDirect(
                IMAGE_SIZE * IMAGE_SIZE * 3 * 4
            ).order(ByteOrder.nativeOrder())

            val pixels = IntArray(IMAGE_SIZE * IMAGE_SIZE)

            resized.getPixels(
                pixels, 0, IMAGE_SIZE,
                0, 0, IMAGE_SIZE, IMAGE_SIZE
            )

            for (pixel in pixels) {
                input.putFloat(
                    ((pixel shr 16) and 255).toFloat()
                )
                input.putFloat(
                    ((pixel shr 8) and 255).toFloat()
                )
                input.putFloat(
                    (pixel and 255).toFloat()
                )
            }

            input.rewind()

            val output = Array(1) {
                FloatArray(NUM_CLASSES)
            }

            interpreter.run(input, output)

            val probabilities = labels.indices.associate {
                labels[it] to output[0][it]
            }

            val bestIndex = output[0].indices.maxBy {
                output[0][it]
            }

            return ClassificationResult(
                label = labels[bestIndex],
                confidence = output[0][bestIndex],
                probabilities = probabilities
            )

        } finally {
            if (resized !== bitmap) {
                resized.recycle()
            }
        }
    }

    override fun close() {
        interpreter.close()
    }
}
