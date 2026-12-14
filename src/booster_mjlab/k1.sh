#!/usr/bin/env bash

K1_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
K1_TASK="Mjlab-Velocity-Flat-Amp-DA-Muon-Booster-K1"

# Entrainer : k1train [nombre_envs]  (1024 par defaut)
k1train() {
    local envs="${1:-1024}"
    [ $# -gt 0 ] && shift
    (cd "$K1_DIR" && uv run train "$K1_TASK" --env.scene.num-envs "$envs" "$@")
}

# Reprendre l'entrainement : k1resume [nombre_envs]  (1024 par defaut)
k1resume() {
    local envs="${1:-1024}"
    [ $# -gt 0 ] && shift
    k1train "$envs" --agent.resume True "$@"
}

# Jouer le dernier modele
k1play() {
    local ckpt
    ckpt="$(k1last)"
    if [ -z "$ckpt" ]; then
        echo "Aucun checkpoint trouve"
        return 1
    fi
    echo "Lecture de : $ckpt"
    (cd "$K1_DIR" && uv run play "$K1_TASK" --checkpoint-file "$ckpt" --num-envs 1 "$@")
}

# Checkpoint le plus recent
k1last() {
    find "$K1_DIR/logs" -name 'model_*.pt' -printf '%T@ %p\n' | sort -n | tail -n 1 | cut -d' ' -f2-
}

# Surveiller le GPU
k1gpu() {
    watch -n 1 nvidia-smi
}

# Liste des raccourcis
k1help() {
    echo "k1train [envs]  lancer un entrainement"
    echo "k1resume [envs] reprendre le dernier entrainement"
    echo "k1play          jouer le dernier modele"
    echo "k1last          afficher le dernier checkpoint"
    echo "k1gpu           surveiller le GPU"
}