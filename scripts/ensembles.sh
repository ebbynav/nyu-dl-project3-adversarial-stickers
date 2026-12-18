#!/bin/bash
# Source models of each named patch source, shared by run_e3.sh and run_e4.sh (sourced, not run).
# A single model's name maps to itself. Written with `case`, not an associative array, for macOS bash 3.2.
members() {
    case "$1" in
        cnn4) echo "resnet50,densenet121,convnext_t,effnet_b0" ;;  # unseen: all three ViTs
        vit3) echo "vit_b16,deit_s,swin_t" ;;                      # unseen: all four CNNs
        mix4) echo "resnet50,densenet121,vit_b16,deit_s" ;;        # unseen: ConvNeXt-T, EffNet-B0, Swin-T
        *) echo "$1" ;;
    esac
}
