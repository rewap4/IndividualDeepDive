package org.example

import kotlin.math.sqrt

/** Reads the numeric columns from the customerbehavior CSV lines into an n×d matrix */
fun readCsvToMatrix(lines: List<String>, hasHeader: Boolean, featureIdx: IntArray): Array<DoubleArray> {
    val start = if (hasHeader) 1 else 0
    val n = lines.size - start
    require(n > 0) { "No data rows" }
    val d = featureIdx.size
    val X = Array(n) { DoubleArray(d) }
    var r = 0
    for (i in start until lines.size) {
        val parts = lines[i].split(',')
        val row = DoubleArray(d)
        var j = 0
        while (j < d) {
            row[j] = parts[featureIdx[j]].trim().toDouble()
            j++
        }
        X[r++] = row
    }
    return X
}

/** Z-score normalization per column (mean equivalent to 0, std equivalent to 1) */
fun zscore(X: Array<DoubleArray>): Array<DoubleArray> {
    val n = X.size; val d = X[0].size
    val means = DoubleArray(d)
    val stds = DoubleArray(d)
    for (j in 0 until d) {
        var s = 0.0; for (i in 0 until n) s += X[i][j]
        val m = s / n; means[j] = m
        var v = 0.0; for (i in 0 until n) { val diff = X[i][j] - m; v += diff * diff }
        val st = sqrt(v / (n - 1).coerceAtLeast(1)); stds[j] = if (st == 0.0) 1.0 else st
    }
    val out = Array(n) { DoubleArray(d) }
    for (i in 0 until n) for (j in 0 until d) out[i][j] = (X[i][j] - means[j]) / stds[j]
    return out
}