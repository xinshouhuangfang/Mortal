package com.mortal.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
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
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.mortal.engine.GameState
import com.mortal.engine.UiState

private val FeltGreen = Color(0xFF2A6E3F)
private val TileIvory = Color(0xFFF7F3E8)
private val TileText = Color(0xFF1A1A1A)
private val Highlight = Color(0xFFFFD54F)
private val RiverGreen = Color(0xFF1E5A33)

fun tileName(id: Int): String = when (id) {
    in 0..8 -> "${id + 1}萬"
    in 9..17 -> "${id - 8}筒"
    in 18..26 -> "${id - 17}索"
    else -> arrayOf("東", "南", "西", "北", "白", "發", "中")[id - 27]
}

fun tileTextColor(id: Int): Color = when {
    id == 32 -> Color(0xFF2E7D32) // 發：绿
    id == 33 -> Color(0xFFC62828) // 中：红
    else -> TileText
}

@Composable
fun TableScreen(
    state: UiState,
    onTileDiscard: (Int) -> Unit,
    onAction: (Int) -> Unit,
    onNewGame: () -> Unit,
) {
    Surface(modifier = Modifier.fillMaxSize(), color = FeltGreen) {
        when (state) {
            is UiState.Loading -> Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                CircularProgressIndicator()
            }
            is UiState.GameOver -> GameOverScreen(state.scores, onNewGame)
            is UiState.HumanTurn -> GameTable(state, onTileDiscard, onAction)
        }
    }
}

@Composable
private fun GameOverScreen(scores: IntArray, onNewGame: () -> Unit) {
    Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Text("游戏结束", color = Color.White, fontSize = 28.sp, fontWeight = FontWeight.Bold)
            Spacer(Modifier.height(16.dp))
            Text(
                "你(东家) ${net(scores[0])}  |  AI ${net(scores[1])} / ${net(scores[2])} / ${net(scores[3])}",
                color = Color.White, fontSize = 18.sp,
            )
            Spacer(Modifier.height(24.dp))
            OutlinedButton(onClick = onNewGame) { Text("再来一局") }
        }
    }
}

private fun net(score: Int) = if (score - 25000 >= 0) "+${score - 25000}" else "${score - 25000}"

@Composable
private fun GameTable(
    state: UiState.HumanTurn,
    onTileDiscard: (Int) -> Unit,
    onAction: (Int) -> Unit,
) {
    val s = state.state
    // 座位：bottom=0(人) right=1 top=2 left=3
    Column(Modifier.fillMaxSize()) {
        StatusBar(s, state.scores)
        Row(Modifier.fillMaxWidth().weight(1f)) {
            // 左家（seat 3）：竖排牌河
            SideRiver(s.kawa[3], s.handCounts[3], vertical = true)
            // 中间：上家牌河 + 中央信息 + 副露
            Column(Modifier.weight(1f)) {
                TopRiver(s.kawa[2], s.handCounts[2], s.fuuro[2])
                CenterInfo(s, Modifier.weight(1f))
                BottomArea(s, onTileDiscard)
            }
            SideRiver(s.kawa[1], s.handCounts[1], vertical = true)
        }
        ActionButtons(s, onAction)
    }
}

@Composable
private fun StatusBar(s: GameState, scores: IntArray) {
    Row(
        Modifier.fillMaxWidth().background(RiverGreen).padding(6.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Text("第${s.kyoku}局 · 余${s.tilesLeft}张", color = Color.White, fontSize = 14.sp)
        Text(
            "你 ${net(scores[0])}   AI ${net(scores[1])}/${net(scores[2])}/${net(scores[3])}",
            color = Color.White, fontSize = 14.sp,
        )
    }
}

@Composable
private fun SideRiver(kawa: List<Int>, handCount: Int, vertical: Boolean) {
    Column(
        Modifier.width(56.dp).fillMaxSize().padding(4.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Text("${handCount}张", color = Color.White, fontSize = 12.sp)
        Spacer(Modifier.height(4.dp))
        if (vertical) {
            kawa.chunked(6).forEach { col ->
                Row { col.forEach { MiniTile(it) } }
            }
        }
    }
}

@Composable
private fun TopRiver(kawa: List<Int>, handCount: Int, fuuro: List<List<Int>>) {
    Column(Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 4.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("${handCount}张", color = Color.White, fontSize = 12.sp)
            Spacer(Modifier.width(8.dp))
            FuuroRow(fuuro)
        }
        Spacer(Modifier.height(2.dp))
        RiverGrid(kawa)
    }
}

@Composable
private fun CenterInfo(s: GameState, modifier: Modifier = Modifier) {
    Box(modifier.fillMaxWidth(), contentAlignment = Alignment.Center) {
        Text(
            if (s.canDiscard) "轮到你切牌" else "请选择动作",
            color = Color.White, fontSize = 16.sp,
        )
    }
}

@Composable
private fun BottomArea(s: GameState, onTileDiscard: (Int) -> Unit) {
    Column(Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 4.dp)) {
        FuuroRow(s.fuuro[0])
        RiverGrid(s.kawa[0])
        Spacer(Modifier.height(6.dp))
        HumanHand(s, onTileDiscard)
    }
}

@Composable
private fun FuuroRow(fuuro: List<List<Int>>) {
    if (fuuro.isEmpty()) return
    Row {
        fuuro.forEach { meld ->
            Row(Modifier.padding(end = 6.dp)) {
                meld.forEach { MiniTile(it) }
            }
        }
    }
}

@Composable
private fun RiverGrid(kawa: List<Int>) {
    val rows = (kawa.size + 5) / 6
    Column {
        for (r in 0 until maxOf(rows, 1)) {
            Row {
                for (c in 0 until 6) {
                    val idx = r * 6 + c
                    if (idx < kawa.size) MiniTile(kawa[idx]) else BlankMini()
                }
            }
        }
    }
}

@Composable
private fun HumanHand(s: GameState, onTileDiscard: (Int) -> Unit) {
    // 手牌（含刚摸的牌）；听/荣/碰响应时不拆分。
    var hand = s.tehai.toMutableList()
    val drawn = s.lastTsumo
    if (s.canDiscard && drawn >= 0 && hand.contains(drawn)) {
        hand.remove(drawn)
        hand.add(drawn)
    }
    Row(horizontalArrangement = Arrangement.Center) {
        hand.forEach { tile ->
            val isDrawn = tile == drawn && s.canDiscard
            Tile(
                id = tile,
                modifier = Modifier.padding(horizontal = 1.dp),
                onClick = if (s.canDiscard) ({ onTileDiscard(tile) }) else null,
                highlight = isDrawn,
                textSize = 16.sp,
            )
        }
    }
}

@Composable
private fun ActionButtons(s: GameState, onAction: (Int) -> Unit) {
    Row(
        Modifier.fillMaxWidth().background(RiverGreen).padding(6.dp),
        horizontalArrangement = Arrangement.Center,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (s.canTsumoAgari) ActionButton("和(自摸)") { onAction(43) }
        if (s.canRonAgari) ActionButton("荣和") { onAction(43) }
        if (s.canPon) ActionButton("碰") { onAction(41) }
        if (s.canKan) ActionButton("杠") { onAction(42) }
        if (s.canPass) ActionButton("过") { onAction(45) }
    }
}

@Composable
private fun ActionButton(label: String, onClick: () -> Unit) {
    OutlinedButton(onClick = onClick, modifier = Modifier.padding(horizontal = 6.dp)) {
        Text(label, color = Color.White, fontSize = 16.sp)
    }
}

@Composable
private fun MiniTile(id: Int) {
    Box(
        Modifier.size(width = 22.dp, height = 30.dp)
            .background(TileIvory, RoundedCornerShape(3.dp))
            .padding(1.dp),
        contentAlignment = Alignment.Center,
    ) {
        Text(tileName(id), fontSize = 9.sp, color = tileTextColor(id), textAlign = TextAlign.Center)
    }
}

@Composable
private fun BlankMini() {
    Box(Modifier.size(width = 22.dp, height = 30.dp))
}

@Composable
private fun Tile(
    id: Int,
    modifier: Modifier = Modifier,
    onClick: (() -> Unit)? = null,
    highlight: Boolean = false,
    textSize: androidx.compose.ui.unit.TextUnit = 14.sp,
) {
    var m = modifier
        .size(width = 34.dp, height = 48.dp)
        .background(TileIvory, RoundedCornerShape(4.dp))
    if (highlight) m = m.border(3.dp, Highlight, RoundedCornerShape(4.dp))
    else m = m.border(1.dp, Color(0xFF999999), RoundedCornerShape(4.dp))
    if (onClick != null) m = m.clickable { onClick() }
    Box(m, contentAlignment = Alignment.Center) {
        Text(tileName(id), fontSize = textSize, color = tileTextColor(id), textAlign = TextAlign.Center)
    }
}
