
package com.ecosort.ai

import android.content.ContentUris
import android.content.Context
import android.provider.MediaStore

class GalleryRepository(private val context: Context) {

    fun loadImages(): List<GalleryImage> {
        val images = mutableListOf<GalleryImage>()

        val collection = MediaStore.Images.Media.EXTERNAL_CONTENT_URI

        val projection = arrayOf(
            MediaStore.Images.Media._ID,
            MediaStore.Images.Media.DISPLAY_NAME,
            MediaStore.Images.Media.MIME_TYPE
        )

        val sortOrder =
            "${MediaStore.Images.Media.DATE_ADDED} DESC"

        context.contentResolver.query(
            collection,
            projection,
            null,
            null,
            sortOrder
        )?.use { cursor ->

            val idColumn =
                cursor.getColumnIndexOrThrow(MediaStore.Images.Media._ID)

            val nameColumn =
                cursor.getColumnIndexOrThrow(MediaStore.Images.Media.DISPLAY_NAME)

            val mimeColumn =
                cursor.getColumnIndexOrThrow(MediaStore.Images.Media.MIME_TYPE)

            while (cursor.moveToNext()) {
                val id = cursor.getLong(idColumn)
                val name = cursor.getString(nameColumn) ?: "Unknown"
                val mime = cursor.getString(mimeColumn) ?: "image/*"

                val uri = ContentUris.withAppendedId(
                    collection,
                    id
                )

                images.add(
                    GalleryImage(
                        id = id,
                        uri = uri,
                        name = name,
                        mimeType = mime
                    )
                )
            }
        }
        android.util.Log.d("EcoSortGallery", "Total images found: ${images.size}")
        return images
    }
}
