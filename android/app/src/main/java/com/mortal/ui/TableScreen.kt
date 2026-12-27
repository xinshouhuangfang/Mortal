package com.mortal.ui

import android.content.Context
import android.graphics.BitmapFactory
import android.util.LruCache
import androidx.compose.foundation.Image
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
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.mortal.engine.GameState
import com.mortal.engine.UiState

// ---- 视觉主题（对齐 mortal/human_gui.py 的 COLOR_*）----
private val FeltGreen = Color(0xFF1B3A2A)      // COLOR_BG 毛毡
private val TableGreen = Color(0xFF275440)     // COLOR_TABLE 中央牌桌
private val RiverGreen = Color(0xFF204735)     // COLOR_RIVER 牌河槽
private val BorderGreen = Color(0xFF0E2419)    // COLOR_BORDER 边框
private val HandBg = Color(0xFF122A1C)         // COLOR_HAND_BG 手牌托盘
private val HandBorder = Color(0xFF4D8266)     // COLOR_HAND_BORDER
private val InfoText = Color(0xFFE8F2EC)       // COLOR_INFO
private val HighlightOrange = Color(0xFFFF6D00) // HL_COLOR 待碰/杠/荣高亮
private val HoverYellow = Color(0xFFFFD54F)     // 手牌 hover
private val TileIvory = Color(0xFFF7F3E8)       // 牌底（若贴图透明则兜底）

// ---- 牌尺寸（33x59 比例；横牌=竖牌宽高互换）----
private val RiverW = 14.dp                    // 竖牌宽（横牌高）
private val RiverH = 25.dp                    // 竖牌高（横牌宽）
private val HandW = 28.dp
private val HandH = 50.dp
private val RiverCols = 7
private val RiverReserveRows = 3              // 牌河 3 排；超 21 张才动态加第 4 排

// 座位：bottom=0(自己) right=1 top=2 left=3
private fun seatAngle(seat: Int): Int = when (seat) {
    1 -> 90
    2 -> 180
    3 -> 270
    else -> 0
}

// tile id -> 贴图名（与 convert_tiles.py 一致）
private fun tileImageName(id: Int): String = when {
    id < 0 -> "bk"
    id in 0..8 -> "ms${id + 1}"
    id in 9..17 -> "ps${id - 8}"
    id in 18..26 -> "ss${id - 17}"
    id == 27 -> "ji_e"; id == 28 -> "ji_s"; id == 29 -> "ji_w"; id == 30 -> "ji_n"
    id == 31 -> "ji_c"; id == 32 -> "ji_h"; id == 33 -> "no"
    else -> "bk"
}

/** assets/tiles/ 图片缓存（140 张小图，key=文件名）。 */
private object TileImages {
    private const val MAX = 256
    private val cache = object : LruCache<String, ImageBitmap>(MAX) {}

    fun load(context: Context, id: Int, angle: Int): ImageBitmap {
        val key = "${tileImageName(id)}_r$angle"
        return cache.get(key) ?: run {
            val bmp = BitmapFactory.decodeStream(context.assets.open("tiles/tile_$key.png"))
            val ib = bmp.asImageBitmap()
            cache.put(key, ib)
            ib
        }
    }
}

/** 图片牌：id<0 为牌背；angle 为 0/90/180/270 的贴图角度。 */
@Composable
private fun Tile(
    id: Int,
    angle: Int,
    modifier: Modifier = Modifier,
    highlighted: Boolean = false,
    onClick: (() -> Unit)? = null,
) {
    val context = LocalContext.current
    val img = remember(id, angle) { TileImages.load(context, id, angle) }
    val shape = RoundedCornerShape(3.dp)
    val borderColor = if (highlighted) HighlightOrange else Color(0xFF8A8A8A)
    Box(
        modifier
            .clip(shape)
            .background(TileIvory)
            .border(if (highlighted) 2.dp else 1.dp, borderColor, shape)
            .then(if (onClick != null) Modifier.clickable { onClick() } else Modifier),
    ) {
        Image(
            bitmap = img,
            contentDescription = null,
            contentScale = ContentScale.FillBounds,
            modifier = Modifier.fillMaxSize(),
        )
    }
}

@Composable
fun TableScreen(
    state: UiState,
    onTileDiscard: (Int) -> Unit,
    onAction: (Int) -> Unit,
    onNewGame: () -> Unit,
    onExit: () -> Unit,
) {
    Surface(modifier = Modifier.fillMaxSize(), color = FeltGreen) {
        when (state) {
            is UiState.Loading -> Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                CircularProgressIndicator()
            }
            is UiState.GameOver -> GameOverScreen(state.scores, onNewGame, onExit)
            is UiState.HumanTurn -> GameTable(state, onTileDiscard, onAction)
        }
    }
}

@Composable
private fun GameOverScreen(scores: IntArray, onNewGame: () -> Unit, onExit: () -> Unit) {
    Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Text("游戏结束", color = InfoText, fontSize = 28.sp, fontWeight = FontWeight.Bold)
            Spacer(Modifier.height(16.dp))
            Text(
                "你(东家) ${net(scores[0])}  |  AI ${net(scores[1])} / ${net(scores[2])} / ${net(scores[3])}",
                color = InfoText, fontSize = 18.sp,
            )
            Spacer(Modifier.height(24.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(16.dp)) {
                OutlinedButton(onClick = onNewGame) { Text("再来一局", color = InfoText) }
                OutlinedButton(onClick = onExit) { Text("退出", color = InfoText) }
            }
        }
    }
}

private fun net(score: Int) = if (score - 25000 >= 0) "+${score - 25000}" else "${score - 25000}"

private fun kyokuName(kyoku: Int): String =
    if (kyoku < 4) "东${kyoku + 1}局" else "南${kyoku - 3}局"

@Composable
private fun GameTable(
    state: UiState.HumanTurn,
    onTileDiscard: (Int) -> Unit,
    onAction: (Int) -> Unit,
) {
    val s = state.state
    Column(Modifier.fillMaxSize()) {
        StatusBar(s, state.scores)
        Box(Modifier.fillMaxWidth().weight(1f).padding(horizontal = 4.dp)) {
            // 上家（seat 2）暗手牌 + 副露：贴顶
            TopHandFuuro(s, Modifier.align(Alignment.TopCenter))

            // 牌桌（居中）：四家牌河 + 中央正方形
            Column(
                Modifier.align(Alignment.Center),
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                RiverHorizontal(s.kawa[2], pos = "top", seat = 2, highlightSeat = s.targetActor)
                Row(verticalAlignment = Alignment.CenterVertically) {
                    RiverVertical(s.kawa[3], pos = "left", seat = 3, highlightSeat = s.targetActor)
                    TableCenter(s)
                    RiverVertical(s.kawa[1], pos = "right", seat = 1, highlightSeat = s.targetActor)
                }
                RiverHorizontal(s.kawa[0], pos = "bottom", seat = 0, highlightSeat = s.targetActor)
            }

            // 自己（seat 0）副露 + 手牌：贴底
            Column(
                Modifier.align(Alignment.BottomCenter),
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                FuuroArea(s.fuuro[0], s.fuuroFrom[0], seat = 0)
                HumanHand(s, onTileDiscard)
            }

            // 左右家副露 + 暗手牌：独立定位在两侧
            Column(Modifier.align(Alignment.CenterStart)) {
                FuuroArea(s.fuuro[3], s.fuuroFrom[3], seat = 3)
                ConcealedHandCol(s.handCounts[3], seat = 3)
            }
            Column(Modifier.align(Alignment.CenterEnd)) {
                FuuroArea(s.fuuro[1], s.fuuroFrom[1], seat = 1)
                ConcealedHandCol(s.handCounts[1], seat = 1)
            }
        }
        ActionButtons(s, onAction)
    }
}

/** 上家（seat 2）暗手牌牌背横排 + 副露（牌河在牌桌里单独渲染）。 */
@Composable
private fun TopHandFuuro(s: GameState, modifier: Modifier = Modifier) {
    Column(modifier, horizontalAlignment = Alignment.CenterHorizontally) {
        Row {
            repeat(maxOf(s.handCounts[2], 0)) {
                Tile(-1, 180, Modifier.size(RiverW, RiverH))
            }
        }
        FuuroArea(s.fuuro[2], s.fuuroFrom[2], seat = 2)
    }
}

/** 左右家（seat 1/3）暗手牌竖排（牌背）。 */
@Composable
private fun ConcealedHandCol(count: Int, seat: Int) {
    val angle = seatAngle(seat)
    Column {
        repeat(maxOf(count, 0)) {
            Tile(-1, angle, Modifier.size(RiverH, RiverW))
        }
    }
}

/** 中央风盘：6 列宽（与牌河对齐），显示局数/本场/供托/余牌。 */
@Composable
private fun TableCenter(s: GameState) {
    val side = (RiverW.value * RiverCols).dp
    Box(
        Modifier
            .size(side, side)
            .background(TableGreen)
            .border(2.dp, BorderGreen),
        contentAlignment = Alignment.Center,
    ) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Text(kyokuName(s.kyoku), color = InfoText, fontSize = 15.sp, fontWeight = FontWeight.Bold)
            Text("余${s.tilesLeft}张", color = InfoText, fontSize = 12.sp)
            if (s.honba > 0) Text("${s.honba}本场", color = InfoText, fontSize = 11.sp)
            if (s.kyotaku > 0) Text("供托${s.kyotaku}", color = InfoText, fontSize = 11.sp)
        }
    }
}

/** 牌河网格映射（复刻 human_gui.py::river_grid_cell）。 */
private fun riverGridCell(pos: String, idx: Int, nTiles: Int): Pair<Int, Int> {
    val r = idx / RiverCols
    val c = idx % RiverCols
    val nRows = maxOf(RiverReserveRows, (nTiles + RiverCols - 1) / RiverCols)
    return when (pos) {
        "top" -> (nRows - 1 - r) to (RiverCols - 1 - c)
        "right" -> (RiverCols - 1 - c) to r
        "left" -> c to (nRows - 1 - r)
        else -> r to c // bottom
    }
}

/** 横排牌河（上下家），牌为竖牌。 */
@Composable
private fun RiverHorizontal(tiles: List<Int>, pos: String, seat: Int, highlightSeat: Int) {
    val nRows = maxOf(RiverReserveRows, (tiles.size + RiverCols - 1) / RiverCols)
    val grid = Array(nRows) { arrayOfNulls<Int>(RiverCols) }
    tiles.indices.forEach { idx ->
        val (r, c) = riverGridCell(pos, idx, tiles.size)
        grid[r][c] = idx
    }
    Column(Modifier.background(RiverGreen).border(1.dp, BorderGreen)) {
        for (r in 0 until nRows) {
            Row {
                for (c in 0 until RiverCols) {
                    val idx = grid[r][c]
                    if (idx == null) {
                        Box(Modifier.size(RiverW, RiverH))
                    } else {
                        val highlight = seat == highlightSeat && idx == tiles.size - 1
                        Tile(
                            tiles[idx], seatAngle(seat),
                            Modifier.size(RiverW, RiverH),
                            highlighted = highlight,
                        )
                    }
                }
            }
        }
    }
}

/** 竖排牌河（左右家），牌为横牌。 */
@Composable
private fun RiverVertical(tiles: List<Int>, pos: String, seat: Int, highlightSeat: Int) {
    val nRows = maxOf(RiverReserveRows, (tiles.size + RiverCols - 1) / RiverCols)
    val grid = Array(RiverCols) { arrayOfNulls<Int>(nRows) }
    tiles.indices.forEach { idx ->
        val (r, c) = riverGridCell(pos, idx, tiles.size)
        grid[r][c] = idx
    }
    Row(Modifier.background(RiverGreen).border(1.dp, BorderGreen)) {
        for (c in 0 until nRows) {
            Column {
                for (r in 0 until RiverCols) {
                    val idx = grid[r][c]
                    if (idx == null) {
                        Box(Modifier.size(RiverH, RiverW))
                    } else {
                        val highlight = seat == highlightSeat && idx == tiles.size - 1
                        Tile(
                            tiles[idx], seatAngle(seat),
                            Modifier.size(RiverH, RiverW),
                            highlighted = highlight,
                        )
                    }
                }
            }
        }
    }
}

private data class MeldCell(val tile: Int, val laid: Boolean)

/** 大明杠的横置牌位置（复刻 human_gui.py 的 laid_pos）。 */
private fun laidPos(from: Int, seat: Int): Int? {
    if (from < 0) return null
    return when ((from - seat + 4) % 4) {
        1 -> 3
        2 -> 1
        3 -> 0
        else -> null
    }
}

private fun buildMeldCells(fuuro: List<List<Int>>, fuuroFrom: List<Int>, seat: Int): List<MeldCell?> {
    val cells = mutableListOf<MeldCell?>()
    fuuro.forEachIndexed { mi, mel ->
        val from = fuuroFrom.getOrElse(mi) { -1 }
        val laid = if (mel.size == 4) laidPos(from, seat) else null
        mel.forEachIndexed { ti, t -> cells.add(MeldCell(t, laid != null && ti == laid)) }
        if (mi < fuuro.size - 1) cells.add(null)
    }
    return cells
}

/** 副露：上下家横排，左右家竖排；大明杠放杠方横置。 */
@Composable
private fun FuuroArea(fuuro: List<List<Int>>, fuuroFrom: List<Int>, seat: Int) {
    if (fuuro.isEmpty()) return
    val base = seatAngle(seat)
    val cells = buildMeldCells(fuuro, fuuroFrom, seat)
    val horizontal = seat == 0 || seat == 2
    val ordered = if (seat == 0 || seat == 3) cells else cells.reversed()

    if (horizontal) {
        Row {
            ordered.forEach { cell ->
                if (cell == null) {
                    Spacer(Modifier.width(6.dp))
                } else {
                    val angle = (base + if (cell.laid) 90 else 0) % 360
                    Tile(cell.tile, angle, Modifier.size(RiverW, RiverH))
                }
            }
        }
    } else {
        Column {
            ordered.forEach { cell ->
                if (cell == null) {
                    Spacer(Modifier.height(6.dp))
                } else {
                    val angle = (base + if (cell.laid) 90 else 0) % 360
                    Tile(cell.tile, angle, Modifier.size(RiverH, RiverW))
                }
            }
        }
    }
}

/** 自己手牌：摸牌拆分到最右，可弃牌时点击。 */
@Composable
private fun HumanHand(s: GameState, onTileDiscard: (Int) -> Unit) {
    val drawn = s.lastTsumo
    val discardable = s.canDiscard
    val others = s.tehai.toMutableList()
    val splitDrawn = discardable && drawn >= 0 && drawn in others
    if (splitDrawn) others.remove(drawn)

    Row(
        Modifier
            .background(HandBg)
            .border(2.dp, HandBorder, RoundedCornerShape(4.dp))
            .padding(horizontal = 4.dp, vertical = 3.dp),
        horizontalArrangement = Arrangement.Center,
    ) {
        others.forEach { tile ->
            Tile(
                tile, 0,
                Modifier.size(HandW, HandH).padding(horizontal = 0.5.dp),
                onClick = if (discardable) ({ onTileDiscard(tile) }) else null,
            )
        }
        if (splitDrawn) {
            Spacer(Modifier.width(6.dp))
            Tile(
                drawn, 0,
                Modifier.size(HandW, HandH).padding(horizontal = 0.5.dp),
                onClick = if (discardable) ({ onTileDiscard(drawn) }) else null,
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
        Text(label, color = InfoText, fontSize = 16.sp)
    }
}

@Composable
private fun StatusBar(s: GameState, scores: IntArray) {
    Row(
        Modifier.fillMaxWidth().background(BorderGreen).padding(6.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Text("第${s.kyoku}局 · 余${s.tilesLeft}张", color = InfoText, fontSize = 13.sp)
        Text(
            "你 ${net(scores[0])}   AI ${net(scores[1])}/${net(scores[2])}/${net(scores[3])}",
            color = InfoText, fontSize = 13.sp,
        )
    }
}
