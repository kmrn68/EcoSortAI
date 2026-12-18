
package com.ecosort.ai

import android.net.Uri

data class GalleryImage(
    val id: Long,
    val uri: Uri,
    val name: String,
    val mimeType: String
)
