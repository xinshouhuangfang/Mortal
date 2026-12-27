package com.mortal

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import ai.onnxruntime.OrtEnvironment
import com.mortal.engine.GameViewModel
import com.mortal.engine.Policy
import com.mortal.engine.UiState
import com.mortal.ui.TableScreen
import java.io.File
import java.io.FileOutputStream

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val policy = loadPolicy()

        setContent {
            val viewModel: GameViewModel = viewModel()
            LaunchedEffect(Unit) { viewModel.attach(policy) }
            val state by viewModel.uiState.collectAsStateWithLifecycle()
            TableScreen(
                state = state,
                onTileDiscard = { tile -> viewModel.onHumanAction(tile) },
                onAction = { action -> viewModel.onHumanAction(action) },
                onNewGame = { viewModel.newGame() },
                onExit = { finish() },
            )
        }
    }

    private fun loadPolicy(): Policy {
        val env = OrtEnvironment.getEnvironment()
        val modelFile = File(filesDir, "mortal_policy.onnx")
        if (!modelFile.exists()) {
            assets.open("mortal_policy.onnx").use { input ->
                FileOutputStream(modelFile).use { output -> input.copyTo(output) }
            }
        }
        return Policy(env, modelFile.absolutePath)
    }
}
