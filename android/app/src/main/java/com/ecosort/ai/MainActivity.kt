package com.ecosort.ai

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.ecosort.ai.ui.screens.CameraScreen
import com.ecosort.ai.ui.screens.HomeScreen
import com.ecosort.ai.ui.screens.ResultScreen
import com.ecosort.ai.ui.theme.EcoSortAITheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            EcoSortAITheme {
                EcoSortApp()
            }
        }
    }
}

/** Gallery permissions exactly as the original app requested them. */
private fun galleryPermissions(): Array<String> = when {
    Build.VERSION.SDK_INT >= 34 -> arrayOf(
        Manifest.permission.READ_MEDIA_IMAGES,
        Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED
    )
    Build.VERSION.SDK_INT >= 33 -> arrayOf(Manifest.permission.READ_MEDIA_IMAGES)
    else -> arrayOf(Manifest.permission.READ_EXTERNAL_STORAGE)
}

@Composable
fun EcoSortApp(vm: EcoSortViewModel = viewModel()) {
    val context = LocalContext.current
    val state by vm.state.collectAsStateWithLifecycle()

    val permissions = galleryPermissions()
    fun hasGalleryAccess() = permissions.any {
        ContextCompat.checkSelfPermission(context, it) == PackageManager.PERMISSION_GRANTED
    }

    val galleryPermissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) {
        if (hasGalleryAccess()) vm.navigate(Screen.Gallery)
        else vm.reportError("Image access permission was not granted.")
    }

    // Back: return to Home from any other screen; on Home let the system close the app.
    BackHandler(enabled = state.screen != Screen.Home) { vm.onBack() }

    Surface(
        modifier = Modifier.fillMaxSize(),
        color = MaterialTheme.colorScheme.background
    ) {
        when (state.screen) {
            Screen.Home -> HomeScreen(
                errorMessage = state.error,
                onOpenCamera = { vm.navigate(Screen.Camera) },
                onOpenGallery = {
                    if (hasGalleryAccess()) vm.navigate(Screen.Gallery)
                    else galleryPermissionLauncher.launch(permissions)
                }
            )

            Screen.Camera -> CameraScreen(
                isBusy = vm::isBusy,
                onBack = { vm.goHome() },
                onPhoto = { vm.classify(it) },
                onError = { vm.reportError(it) },
                errorMessage = state.error
            )

            Screen.Gallery -> GalleryScreen { bitmap -> vm.classify(bitmap) }

            Screen.Result -> ResultScreen(
                state = state,
                onScanAnother = { vm.scanAnother() },
                onHome = { vm.goHome() }
            )
        }
    }
}
