package com.ecosort.ai.camera

import android.graphics.Bitmap
import android.graphics.Matrix
import androidx.camera.core.ImageProxy

private const val MAX_SIDE = 1280

/**
 * Converts a captured [ImageProxy] into an upright, reasonably sized Bitmap.
 * The proxy is always closed. Must be called off the main thread.
 *
 * The 224x224 resize required by the model is done by the existing
 * WasteClassifier, so it is intentionally not duplicated here.
 */
fun ImageProxy.toUprightBitmap(): Bitmap {
    try {
        val rotation = imageInfo.rotationDegrees
        val raw = toBitmap()

        val scale = MAX_SIDE.toFloat() / maxOf(raw.width, raw.height)
        val matrix = Matrix()
        if (scale < 1f) matrix.postScale(scale, scale)
        if (rotation != 0) matrix.postRotate(rotation.toFloat())

        if (matrix.isIdentity) return raw

        val out = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, matrix, true)
        if (out !== raw) raw.recycle()
        return out
    } finally {
        close()
    }
}
