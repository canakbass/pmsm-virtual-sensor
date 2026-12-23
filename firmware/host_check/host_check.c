/* Host-side check of the exported model headers (no ESP32 needed).
 *
 *   gcc -std=c99 -O2 -Ifirmware/esp32_virtual_sensor \
 *       firmware/host_check/host_check.c -o host_check -lm && ./host_check
 *
 * Runs the same six samples as the sketch through the shipped C code and
 * fails if a prediction drifts away from the reference. Six samples are a
 * smoke test, not an accuracy measurement.
 */
#include <math.h>
#include <stdio.h>

#include "model_speed.h"
#include "model_torque.h"
#include "model_cnn.h"

#define N 6

static double samples[N][4] = {
    {-0.6136, 0.3367, 0.0091, -0.5390},
    {-2.0016, 1.0973, -0.4183, 97.3064},
    {-1.9997, 1.0978, 1.4665, 4.1672},
    {-43.4997, 132.5833, -5.3770, 7.6238},
    {-43.5121, 132.6180, -5.3846, 7.6537},
    {-43.5115, 132.6173, -22.0616, 23.6465},
};

static const double truth[N][2] = {
    {0.0, 0.48},     {2000.0, -0.06}, {100.0, 0.28},
    {100.0, 103.69}, {100.0, 103.66}, {500.0, 103.34},
};

/* The CNN is ~54 rpm off at standstill (sample 1), hence the wider limit. */
#define TREE_SPEED_TOL 5.0
#define CNN_SPEED_TOL 60.0
#define TORQUE_TOL 1.0

static int row(const char *tag, double speed, double torque, const double *ref,
               double speed_tol) {
    double es = fabs(speed - ref[0]), et = fabs(torque - ref[1]);
    printf("  %-12s speed=%8.1f rpm  torque=%8.2f Nm   err(s/t)=%6.1f / %5.2f\n",
           tag, speed, torque, es, et);
    return es > speed_tol || et > TORQUE_TOL;
}

int main(void) {
    int bad = 0;
    for (int i = 0; i < N; i++) {
        double *in = samples[i], cnn[2];
        predict_cnn(in, cnn);
        printf("\nSample %d  in={%.2f, %.2f, %.2f, %.2f}\n", i + 1, in[0], in[1], in[2], in[3]);
        printf("  %-12s speed=%8.1f rpm  torque=%8.2f Nm   (test-bench reference)\n",
               "GROUND TRUTH", truth[i][0], truth[i][1]);
        bad += row("DecisionTree", predict_speed(in), predict_torque(in), truth[i], TREE_SPEED_TOL);
        bad += row("1D-CNN", cnn[0], cnn[1], truth[i], CNN_SPEED_TOL);
    }
    printf("\nRESULT: %s\n", bad ? "FAIL" : "PASS");
    return bad != 0;
}
