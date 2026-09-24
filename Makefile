.PHONY: setup setup-native sim gui native all run web monitor stop clean

setup:         ## fetch deps + build docker images
	@scripts/setup.sh
setup-native:  ## + macOS venv for the native mjpython window
	@scripts/setup.sh --all
sim:           ## start simulator + web remote
	@scripts/run-sim.sh
gui:           ## RViz + Tk remote in native VNC windows
	@scripts/run-gui.sh
native:        ## native macOS MuJoCo window + Tk remote
	@scripts/run-native.sh
all: native    ## default launch = native windows
run:           ## native MuJoCo window + Python remote (no browser)
	@scripts/run-native.sh
web:           ## containerised sim + web remote + RViz over VNC
	@scripts/run-sim.sh && sleep 8 && scripts/run-gui.sh
monitor:       ## live DDS rates
	@scripts/run-sim.sh monitor
stop:          ## stop everything
	@scripts/stop.sh
clean: stop
	@rm -rf pkg sim/model native vendor
	@echo "cleaned generated dirs (vendor/ too — rerun scripts/setup.sh)"
