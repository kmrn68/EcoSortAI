package com.ecosort.ai.ui.screens

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.net.Uri
import android.provider.Settings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.IconButton
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import android.content.ContextWrapper
import androidx.lifecycle.LifecycleOwner
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import com.ecosort.ai.camera.toUprightBitmap
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/** The hosting activity is the LifecycleOwner; avoids version-specific Local* APIs. */
private fun Context.findLifecycleOwner(): LifecycleOwner {
    var c: Context = this
    while (c is ContextWrapper) {
        if (c is LifecycleOwner) return c
        c = c.baseContext
    }
    error("No LifecycleOwner found for camera")
}

private fun Context.hasCameraPermission() =
    ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED

@Composable
fun CameraScreen(
    isBusy: () -> Boolean,
    onBack: () -> Unit,
    onPhoto: (Bitmap) -> Unit,
    onError: (String) -> Unit,
    errorMessage: String?
) {
    val context = LocalContext.current
    var permissionGranted by remember { mutableStateOf(context.hasCameraPermission()) }
    var permissionAsked by remember { mutableStateOf(false) }

    val launcher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        permissionGranted = granted
        permissionAsked = true
    }

    // Ask once on entry; afterwards the user can use the buttons below.
    LaunchedEffect(Unit) {
        if (!permissionGranted) launcher.launch(Manifest.permission.CAMERA)
    }

    Box(Modifier.fillMaxSize().background(Color.Black)) {
        if (permissionGranted) {
            CameraContent(isBusy, onPhoto, onError, errorMessage)
        } else {
            PermissionDenied(
                askedBefore = permissionAsked,
                onRequest = { launcher.launch(Manifest.permission.CAMERA) },
                onOpenSettings = {
                    context.startActivity(
                        Intent(
                            Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                            Uri.fromParts("package", context.packageName, null)
                        ).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                    )
                }
            )
        }

        IconButton(
            onClick = onBack,
            modifier = Modifier.statusBarsPadding().padding(8.dp),
            colors = IconButtonDefaults.iconButtonColors(
                containerColor = Color.Black.copy(alpha = 0.4f),
                contentColor = Color.White
            )
        ) {
            Text("←", style = MaterialTheme.typography.titleLarge)
        }
    }

    // Re-check when returning from system settings.
    val lifecycleOwner = LocalContext.current.findLifecycleOwner()
    DisposableEffect(lifecycleOwner) {
        val observer = androidx.lifecycle.LifecycleEventObserver { _, event ->
            if (event == androidx.lifecycle.Lifecycle.Event.ON_RESUME) {
                permissionGranted = context.hasCameraPermission()
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }
}

@Composable
private fun PermissionDenied(
    askedBefore: Boolean,
    onRequest: () -> Unit,
    onOpenSettings: () -> Unit
) {
    Column(
        Modifier.fillMaxSize().padding(32.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center
    ) {
        Text("Camera access needed", style = MaterialTheme.typography.titleLarge, color = Color.White)
        Spacer(Modifier.height(8.dp))
        Text(
            if (askedBefore)
                "Permission was denied. You can grant it again, or enable it in the app settings."
            else
                "EcoSort AI needs the camera to photograph the waste item.",
            color = Color.White.copy(alpha = 0.85f)
        )
        Spacer(Modifier.height(20.dp))
        Button(onClick = onRequest, modifier = Modifier.fillMaxWidth()) {
            Text("Grant camera permission")
        }
        Spacer(Modifier.height(8.dp))
        OutlinedButton(onClick = onOpenSettings, modifier = Modifier.fillMaxWidth()) {
            Text("Open app settings", color = Color.White)
        }
    }
}

@Composable
private fun CameraContent(
    isBusy: () -> Boolean,
    onPhoto: (Bitmap) -> Unit,
    onError: (String) -> Unit,
    errorMessage: String?
) {
    val context = LocalContext.current
    val lifecycleOwner = context.findLifecycleOwner()
    val fail: (String) -> Unit = onError

    var lensFacing by remember { mutableStateOf(CameraSelector.LENS_FACING_BACK) }
    var hasBoth by remember { mutableStateOf(false) }
    var cameraReady by remember { mutableStateOf(false) }
    var processing by remember { mutableStateOf(false) }

    val previewView = remember {
        PreviewView(context).apply { scaleType = PreviewView.ScaleType.FILL_CENTER }
    }
    val imageCapture = remember {
        ImageCapture.Builder()
            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
            .build()
    }
    // Capture callbacks + bitmap conversion run here, never on the main thread.
    val captureExecutor: ExecutorService = remember { Executors.newSingleThreadExecutor() }

    DisposableEffect(Unit) {
        onDispose { captureExecutor.shutdown() }
    }

    // Bind / rebind the camera whenever the lens changes; release on leave.
    DisposableEffect(lifecycleOwner, lensFacing) {
        var provider: ProcessCameraProvider? = null
        var disposed = false
        val future = ProcessCameraProvider.getInstance(context)

        future.addListener({
            if (disposed) return@addListener
            try {
                val p = future.get()
                provider = p
                val selector = CameraSelector.Builder().requireLensFacing(lensFacing).build()
                val preview = Preview.Builder().build().also {
                    it.surfaceProvider = previewView.surfaceProvider
                }
                p.unbindAll()
                p.bindToLifecycle(lifecycleOwner, selector, preview, imageCapture)
                hasBoth = p.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA) &&
                        p.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA)
                cameraReady = true
            } catch (e: Exception) {
                cameraReady = false
                onError(
                    if (lensFacing == CameraSelector.LENS_FACING_FRONT)
                        "Front camera is not available on this device."
                    else
                        "Could not start the camera: ${e.message ?: "unknown error"}"
                )
                if (lensFacing == CameraSelector.LENS_FACING_FRONT) {
                    lensFacing = CameraSelector.LENS_FACING_BACK
                }
            }
        }, ContextCompat.getMainExecutor(context))

        onDispose {
            disposed = true
            cameraReady = false
            try { provider?.unbindAll() } catch (_: Exception) { }
        }
    }

    Box(Modifier.fillMaxSize()) {
        AndroidView(factory = { previewView }, modifier = Modifier.fillMaxSize())

        Text(
            "One item · close up · plain background",
            color = Color.White,
            style = MaterialTheme.typography.labelLarge,
            modifier = Modifier
                .align(Alignment.TopCenter)
                .statusBarsPadding()
                .padding(top = 16.dp)
                .background(Color.Black.copy(alpha = 0.45f), RoundedCornerShape(50))
                .padding(horizontal = 14.dp, vertical = 6.dp)
        )

        Column(
            Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(24.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            errorMessage?.let {
                Text(
                    it,
                    color = Color.White,
                    modifier = Modifier
                        .background(Color(0xCCB3261E), RoundedCornerShape(12.dp))
                        .padding(horizontal = 12.dp, vertical = 8.dp)
                )
                Spacer(Modifier.height(12.dp))
            }

            Row(
                Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Spacer(Modifier.size(56.dp))

                // Capture button
                FilledIconButton(
                    onClick = {
                        if (processing || isBusy() || !cameraReady) return@FilledIconButton
                        processing = true
                        imageCapture.takePicture(
                            captureExecutor,
                            object : ImageCapture.OnImageCapturedCallback() {
                                override fun onCaptureSuccess(image: ImageProxy) {
                                    try {
                                        val bitmap = image.toUprightBitmap()
                                        ContextCompat.getMainExecutor(context).execute {
                                            processing = false
                                            onPhoto(bitmap)
                                        }
                                    } catch (e: Exception) {
                                        ContextCompat.getMainExecutor(context).execute {
                                            processing = false
                                            fail("Could not process the photo: ${e.message}")
                                        }
                                    }
                                }

                                override fun onError(exception: ImageCaptureException) {
                                    ContextCompat.getMainExecutor(context).execute {
                                        processing = false
                                        fail("Capture failed: ${exception.message}")
                                    }
                                }
                            }
                        )
                    },
                    enabled = cameraReady && !processing,
                    modifier = Modifier.size(76.dp),
                    shape = CircleShape,
                    colors = IconButtonDefaults.filledIconButtonColors(
                        containerColor = Color.White,
                        contentColor = MaterialTheme.colorScheme.primary,
                        disabledContainerColor = Color.White.copy(alpha = 0.4f)
                    )
                ) {
                    if (processing) {
                        CircularProgressIndicator(Modifier.size(32.dp), strokeWidth = 3.dp)
                    } else {
                        Box(
                            Modifier
                                .size(56.dp)
                                .background(MaterialTheme.colorScheme.primary, CircleShape)
                        )
                    }
                }

                // Switch camera button (only when both cameras exist)
                if (hasBoth) {
                    FilledIconButton(
                        onClick = {
                            if (processing) return@FilledIconButton
                            cameraReady = false
                            lensFacing =
                                if (lensFacing == CameraSelector.LENS_FACING_BACK)
                                    CameraSelector.LENS_FACING_FRONT
                                else CameraSelector.LENS_FACING_BACK
                        },
                        modifier = Modifier.size(56.dp),
                        colors = IconButtonDefaults.filledIconButtonColors(
                            containerColor = Color.Black.copy(alpha = 0.5f),
                            contentColor = Color.White
                        )
                    ) {
                        Text("Flip", style = MaterialTheme.typography.labelLarge)
                    }
                } else {
                    Spacer(Modifier.size(56.dp))
                }
            }
        }
    }
}
