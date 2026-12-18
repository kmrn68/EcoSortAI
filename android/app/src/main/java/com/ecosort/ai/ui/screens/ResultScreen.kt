package com.ecosort.ai.ui.screens

import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.ecosort.ai.EcoSortUiState
import java.util.Locale

private const val MIN_CONFIDENCE = 0.50f
private const val MIN_MARGIN = 0.15f

fun categoryColor(label: String): Color = when (label) {
    "cardboard" -> Color(0xFF8D6E63)
    "glass" -> Color(0xFF26A69A)
    "metal" -> Color(0xFF78909C)
    "paper" -> Color(0xFF5C6BC0)
    "plastic" -> Color(0xFFEF6C00)
    "trash" -> Color(0xFF616161)
    else -> Color(0xFF2E7D32)
}

fun prettyLabel(label: String): String =
    label.replaceFirstChar { it.titlecase(Locale.getDefault()) }

fun percent(p: Float): String = String.format(Locale.US, "%.2f%%", p * 100f)

@Composable
fun ResultScreen(
    state: EcoSortUiState,
    onScanAnother: () -> Unit,
    onHome: () -> Unit
) {
    Column(
        Modifier
            .fillMaxSize()
            .statusBarsPadding()
            .navigationBarsPadding()
            .verticalScroll(rememberScrollState())
            .padding(20.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text(
            "Classification Result",
            style = MaterialTheme.typography.headlineSmall,
            color = MaterialTheme.colorScheme.primary,
            fontWeight = FontWeight.Bold
        )
        Spacer(Modifier.height(16.dp))

        Card(
            modifier = Modifier.fillMaxWidth().height(300.dp),
            shape = RoundedCornerShape(24.dp),
            elevation = CardDefaults.cardElevation(4.dp)
        ) {
            val image = state.image
            if (image != null) {
                Image(
                    bitmap = image.asImageBitmap(),
                    contentDescription = "Captured image",
                    modifier = Modifier.fillMaxSize(),
                    contentScale = ContentScale.Crop
                )
            }
        }

        Spacer(Modifier.height(16.dp))

        when {
            state.isClassifying -> {
                Spacer(Modifier.height(24.dp))
                CircularProgressIndicator()
                Spacer(Modifier.height(8.dp))
                Text("Analysing image…")
            }

            state.result != null -> {
                val result = state.result
                val sorted = result.probabilities.values.sortedDescending()
                val margin = sorted[0] - (sorted.getOrNull(1) ?: 0f)
                // Not confident: low top probability, or two classes almost tied.
                val uncertain = result.confidence < MIN_CONFIDENCE || margin < MIN_MARGIN
                val color = if (uncertain) Color(0xFF9E9E9E) else categoryColor(result.label)

                Card(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(24.dp),
                    colors = CardDefaults.cardColors(containerColor = color.copy(alpha = 0.12f))
                ) {
                    Row(
                        Modifier.padding(20.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Box(Modifier.size(18.dp).background(color, CircleShape))
                        Spacer(Modifier.width(12.dp))
                        Column {
                            if (uncertain) {
                                Text(
                                    "Not sure",
                                    style = MaterialTheme.typography.titleLarge,
                                    fontWeight = FontWeight.Bold
                                )
                                Text(
                                    "Best guess: ${prettyLabel(result.label)} " +
                                        "(${percent(result.confidence)}). " +
                                        "Try a single item, close up, on a plain background.",
                                    style = MaterialTheme.typography.bodyMedium
                                )
                            } else {
                                Text(
                                    "${prettyLabel(result.label)} — ${percent(result.confidence)}",
                                    style = MaterialTheme.typography.titleLarge,
                                    fontWeight = FontWeight.Bold
                                )
                            }
                        }
                    }
                }

                Spacer(Modifier.height(16.dp))

                Card(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(24.dp),
                    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface)
                ) {
                    Column(Modifier.padding(20.dp)) {
                        Text(
                            "Probability distribution",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.SemiBold
                        )
                        Spacer(Modifier.height(12.dp))
                        result.probabilities.entries
                            .sortedByDescending { it.value }
                            .forEach { (label, p) ->
                                val isTop = label == result.label
                                Row(
                                    Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween
                                ) {
                                    Text(
                                        prettyLabel(label) + if (isTop) "  ✓" else "",
                                        fontWeight = if (isTop) FontWeight.Bold else FontWeight.Normal
                                    )
                                    Text(
                                        percent(p),
                                        fontWeight = if (isTop) FontWeight.Bold else FontWeight.Normal
                                    )
                                }
                                Spacer(Modifier.height(4.dp))
                                LinearProgressIndicator(
                                    progress = { p.coerceIn(0f, 1f) },
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .height(10.dp)
                                        .clip(RoundedCornerShape(5.dp)),
                                    color = categoryColor(label),
                                    trackColor = Color(0xFFE0E0E0)
                                )
                                Spacer(Modifier.height(12.dp))
                            }
                    }
                }
            }

            state.error != null -> {
                Text(
                    state.error,
                    color = MaterialTheme.colorScheme.error,
                    style = MaterialTheme.typography.bodyLarge
                )
            }
        }

        Spacer(Modifier.height(20.dp))

        Button(
            onClick = onScanAnother,
            enabled = !state.isClassifying,
            modifier = Modifier.fillMaxWidth().height(52.dp),
            shape = RoundedCornerShape(16.dp)
        ) { Text("Scan another") }

        Spacer(Modifier.height(10.dp))

        OutlinedButton(
            onClick = onHome,
            enabled = !state.isClassifying,
            modifier = Modifier.fillMaxWidth().height(52.dp),
            shape = RoundedCornerShape(16.dp)
        ) { Text("Home") }
    }
}

