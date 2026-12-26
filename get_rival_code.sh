#!/bin/sh
# Downloads the published code of the compared rules at the versions used in this work.
set -e
mkdir -p rival_code && cd rival_code
get() { [ -d "$1" ] || git clone -q "https://github.com/$2" "$1"; git -C "$1" checkout -q "$3"; }
get PCoreSet             erjui/PCoreSet               e3216c6
get badge                JordanAsh/badge              a2d18ac
get TypiClust            avihu111/TypiClust           4097a71
get CLUE                 virajprabhu/CLUE             87009d5
get ActiveFT             yichen928/ActiveFT           0687b00
get AL-foundation-models sanketx/AL-foundation-models aa015d2
get uherding             BorealisAI/uherding          75299cd
get CCMA                 Eric-nguyen1402/CCMA         fc0283c
get pcb                  kaist-dmlab/pcb              7f32a1b
get MVPDR                tqwei05/MVPDR                fe7082d   # published disease descriptions
echo "ready"
