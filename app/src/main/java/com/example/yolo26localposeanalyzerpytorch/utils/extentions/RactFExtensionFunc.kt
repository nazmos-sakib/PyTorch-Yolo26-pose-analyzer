package com.example.yolo26localposeanalyzerpytorch.utils.extentions

import android.graphics.RectF
import androidx.compose.ui.geometry.Size
import com.example.yolo26localposeanalyzerpytorch.domain.model.LetterboxResult
import com.example.yolo26localposeanalyzerpytorch.domain.model.ReverseMapping
import kotlin.math.max


/*
*   Model input:      1280 x 1280 (640x640)  (square, YOLO)
    ImageProxy:       1280 x 720    (camera frame, 16:9)
    PreviewView:      1080 x 1080   (your UI view)
    Canvas:           1080 x 2294   (full screen overlay)
* */

fun RectF.mapToPreview(
    mapping: ReverseMapping
): RectF {

    return RectF(
        left * mapping.scale + mapping.dx,
        top * mapping.scale + mapping.dy,
        right * mapping.scale + mapping.dx,
        bottom * mapping.scale + mapping.dy
    )
}

fun RectF.mapFromModel(
    letterbox: LetterboxResult
): RectF {

    val modelSize = 640f

    // Step 1: normalized → model pixels
    /*val left =  left * modelSize
    val top =  top * modelSize
    val right =  right * modelSize
    val bottom =  bottom * modelSize*/

    // Step 2: remove padding
    val x1 = (left - letterbox.padX) / letterbox.scale
    val y1 = (top - letterbox.padY) / letterbox.scale
    val x2 = (right - letterbox.padX) / letterbox.scale
    val y2 = (bottom - letterbox.padY) / letterbox.scale

    return RectF(x1, y1, x2, y2)
}