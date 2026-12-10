# Face test fixtures

Five small portraits for `tests/test_faces.py`. Each is a NASA photograph in the public
domain (a work of the United States government), taken from Wikimedia Commons as its 500 px
thumbnail on 2026-12-10 and shrunk to 240 px wide (JPEG quality 85). No one at the table
is in them, and none is ever enrolled outside the tests.

| File | Person | Commons file | Licence |
|---|---|---|---|
| `armstrong_a.jpg` | Neil Armstrong | `File:Neil_Armstrong_pose.jpg` | Public domain |
| `armstrong_b.jpg` | Neil Armstrong | `File:Portrait_of_Neil_Armstrong.jpg` | Public domain |
| `ride_a.jpg` | Sally Ride | `File:Sally_Ride_(1984).jpg` (NASA) | Public domain |
| `ride_b.jpg` | Sally Ride | `File:Sally_Ride_1979.jpg` | Public domain |
| `aldrin.jpg` | Buzz Aldrin | `File:Buzz_Aldrin.jpg` (NASA) | Public domain |

SFace cosine scores on these files (YuNet 2026may, SFace 2021dec): the same person 0.73 to
0.77, different people 0.22 or less, against the 0.36 match threshold.
