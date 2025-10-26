package org.example

import kotlin.random.Random

/**
 * K-Means and K-Means++ implementation.
 *
 * - `X`: n×d numeric matrix (normalize it first)
 * - init: "random" or "kpp" (K-Means++ D² seeding)
 * - the code stops  when total center shift ≤ tol or maxIter is achieved
 * - Empty clusters are re-seeded from a random point
 *
 * Per-iteration: Returns final centers, labels, iterations, SSE
 *
 * @param X n×d data matrix
 * @param k number of clusters (1 to n)
 * @param maxIter maximum iterations
 * @param tol convergence threshold on total center shift
 * @param init initialization strategy: "random" or "kpp"
 * @param seed random seed
 * @return Fit(centers, labels, iterations, sse)
 */

fun kmeans(
    X: Array<DoubleArray>,
    k: Int,
    maxIter: Int,
    tol: Double,
    init: String,
    seed: Long
): Fit {
    require(k > 0 && k <= X.size) { "k must be in 1..n" }
    val n = X.size
    val d = X[0].size
    val rnd = Random(seed)

    val centers = Array(k) { DoubleArray(d) }
    when (init.lowercase()) {
        "random" -> {
            val used = HashSet<Int>()
            var c = 0
            while (c < k) {
                val idx = rnd.nextInt(n)
                if (used.add(idx)) { centers[c] = X[idx].copyOf(); c++ }
            }
        }
        "kpp" -> {
            var c = 0
            var idx = rnd.nextInt(n)
            for (j in 0 until d) centers[c][j] = X[idx][j]; c++
            val d2 = DoubleArray(n)
            for (i in 0 until n) {
                var s = 0.0; for (j in 0 until d) { val diff = X[i][j] - centers[0][j]; s += diff * diff }
                d2[i] = s
            }
            while (c < k) {
                var sum = 0.0; for (i in 0 until n) sum += d2[i]
                if (sum == 0.0) {
                    val used = HashSet<Int>()
                    var cc = 0
                    while (cc < k) {
                        idx = rnd.nextInt(n)
                        if (used.add(idx)) { centers[cc] = X[idx].copyOf(); cc++ }
                    }
                    break
                }
                val r = rnd.nextDouble() * sum
                var acc = 0.0; var nextIdx = 0
                for (i in 0 until n) { acc += d2[i]; if (acc >= r) { nextIdx = i; break } }
                for (j in 0 until d) centers[c][j] = X[nextIdx][j]
                for (i in 0 until n) {
                    var s = 0.0; for (j in 0 until d) { val diff = X[i][j] - centers[c][j]; s += diff * diff }
                    if (s < d2[i]) d2[i] = s
                }
                c++
            }
        }
        else -> error("init must be 'random' or 'kpp'")
    }

    val labels = IntArray(n)
    var iterations = 0
    while (iterations < maxIter) {
        for (i in 0 until n) {
            var best = 0
            var bestDist = 0.0
            run {
                var s = 0.0; for (j in 0 until d) { val diff = X[i][j] - centers[0][j]; s += diff * diff }
                bestDist = s
            }
            for (c in 1 until k) {
                var s = 0.0; for (j in 0 until d) { val diff = X[i][j] - centers[c][j]; s += diff * diff }
                if (s < bestDist) { bestDist = s; best = c }
            }
            labels[i] = best
        }
        val sums = Array(k) { DoubleArray(d) }
        val counts = IntArray(k)
        for (i in 0 until n) {
            val c = labels[i]; counts[c]++
            for (j in 0 until d) sums[c][j] += X[i][j]
        }
        var shift = 0.0
        for (c in 0 until k) {
            if (counts[c] == 0) {
                val idxR = rnd.nextInt(n)
                for (j in 0 until d) { val diff = centers[c][j] - X[idxR][j]; shift += diff * diff; centers[c][j] = X[idxR][j] }
            } else {
                for (j in 0 until d) {
                    val newVal = sums[c][j] / counts[c]
                    val diff = centers[c][j] - newVal
                    shift += diff * diff
                    centers[c][j] = newVal
                }
            }
        }
        iterations++
        if (shift <= tol) break
    }

    var sse = 0.0
    for (i in 0 until n) {
        val c = labels[i]
        var s = 0.0; for (j in 0 until d) { val diff = X[i][j] - centers[c][j]; s += diff * diff }
        sse += s
    }
    return Fit(centers, labels, iterations, sse)
}
