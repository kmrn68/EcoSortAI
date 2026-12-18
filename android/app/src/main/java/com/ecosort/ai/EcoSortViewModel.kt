package com.ecosort.ai

import android.app.Application
import android.graphics.Bitmap
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.ecosort.ai.ml.ClassificationResult
import com.ecosort.ai.ml.WasteClassifier
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicBoolean

enum class Screen { Home, Camera, Gallery, Result }

data class EcoSortUiState(
    val screen: Screen = Screen.Home,
    /** The image that was captured or picked from the gallery. */
    val image: Bitmap? = null,
    val result: ClassificationResult? = null,
    val isClassifying: Boolean = false,
    val error: String? = null
)

/**
 * Owns navigation state, the single [WasteClassifier] instance and the
 * classification pipeline for both the camera and the gallery.
 */
class EcoSortViewModel(application: Application) : AndroidViewModel(application) {

    private val _state = MutableStateFlow(EcoSortUiState())
    val state: StateFlow<EcoSortUiState> = _state.asStateFlow()

    private val busy = AtomicBoolean(false)
    private val classifierLock = Mutex()
    private var classifier: WasteClassifier? = null

    // ---- navigation ----------------------------------------------------

    fun navigate(screen: Screen) = _state.update { it.copy(screen = screen, error = null) }

    fun goHome() = _state.update {
        it.copy(screen = Screen.Home, image = null, result = null, error = null)
    }

    /** Back button behaviour. Returns false when the app should close. */
    fun onBack(): Boolean = when (_state.value.screen) {
        Screen.Home -> false
        else -> { goHome(); true }
    }

    fun scanAnother() {
        if (busy.get()) return
        _state.update { it.copy(screen = Screen.Camera, image = null, result = null, error = null) }
    }

    fun clearError() = _state.update { it.copy(error = null) }

    fun reportError(message: String) = _state.update { it.copy(error = message) }

    // ---- classification --------------------------------------------------

    /** True while a classification is running; callers use it to block new requests. */
    fun isBusy(): Boolean = busy.get()

    /**
     * Runs the existing [WasteClassifier] on [bitmap] off the main thread and
     * moves to the result screen. Ignored if a request is already running.
     */
    fun classify(bitmap: Bitmap) {
        if (!busy.compareAndSet(false, true)) return

        _state.update {
            it.copy(
                screen = Screen.Result,
                image = bitmap,
                result = null,
                isClassifying = true,
                error = null
            )
        }

        viewModelScope.launch {
            try {
                val result = withContext(Dispatchers.Default) {
                    classifierLock.lock()
                    try {
                        val c = classifier
                            ?: WasteClassifier(getApplication()).also { classifier = it }
                        c.classify(bitmap)
                    } finally {
                        classifierLock.unlock()
                    }
                }
                _state.update { it.copy(result = result, isClassifying = false) }
            } catch (e: Exception) {
                _state.update {
                    it.copy(
                        isClassifying = false,
                        error = e.message ?: "Classification failed"
                    )
                }
            } finally {
                busy.set(false)
            }
        }
    }

    override fun onCleared() {
        classifier?.close()
        classifier = null
        super.onCleared()
    }
}
