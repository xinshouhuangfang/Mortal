package com.mortal.engine

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch

sealed interface UiState {
    data object Loading : UiState
    data class HumanTurn(val state: GameState, val scores: IntArray) : UiState
    data class GameOver(val scores: IntArray) : UiState
}

class GameViewModel : ViewModel() {
    private val _uiState = MutableStateFlow<UiState>(UiState.Loading)
    val uiState: StateFlow<UiState> = _uiState

    private var game: MortalGame? = null

    fun attach(policy: Policy) {
        if (game != null) return
        game = MortalGame(policy)
        newGame()
    }

    fun newGame() {
        val g = game ?: return
        viewModelScope.launch(Dispatchers.Default) {
            val seed1 = 60000L
            val seed2 = kotlin.random.Random.nextInt(1 shl 16).toLong()
            g.newGame(seed1, seed2)
            if (g.advance()) {
                _uiState.value = UiState.GameOver(g.scores())
            } else {
                _uiState.value = UiState.HumanTurn(g.state(), g.scores())
            }
        }
    }

    fun onHumanAction(action: Int, kanTile: Int = -1) {
        val g = game ?: return
        viewModelScope.launch(Dispatchers.Default) {
            if (g.humanAct(action, kanTile)) {
                _uiState.value = UiState.GameOver(g.scores())
            } else {
                _uiState.value = UiState.HumanTurn(g.state(), g.scores())
            }
        }
    }

    override fun onCleared() {
        game?.destroy()
        game = null
    }
}
