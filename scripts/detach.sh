#!/bin/bash
# Launch a long-running job detached from the DSH harness (own session + nohup).
# usage: scripts/detach.sh <logfile> <command...>
set -e
log="$1"; shift

vae96_module_command() {
    local options flag
    shift
    while (($#)); do
        case "$1" in
            --check-hash-based-pycs)
                (($# >= 2)) || return 1
                shift 2
                ;;
            --*|-) return 1 ;;
            -*)
                options=${1#-}
                shift
                while [[ -n $options ]]; do
                    flag=${options:0:1}
                    options=${options:1}
                    case "$flag" in
                        m)
                            [[ ${options:-${1-}} == gamewm.train.vae96_train ]]
                            return
                            ;;
                        W|X)
                            if [[ -z $options ]]; then
                                (($#)) || return 1
                                shift
                            fi
                            break
                            ;;
                        B|b|d|E|i|I|O|P|q|R|s|S|u|v|x) ;;
                        *) return 1 ;;
                    esac
                done
                ;;
            *) return 1 ;;
        esac
    done
    return 1
}

# Only interpreter options before the execution mode are parsed.
# The trainer opens its process log after run admission.
if vae96_module_command "$@"; then
    setsid "$@" --process-log "$log" </dev/null &
else
    setsid nohup "$@" >>"$log" 2>&1 </dev/null &
    echo "detached pid $! log $log"
fi
