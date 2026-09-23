.PHONY: setup setup-native sim gui native all monitor stop clean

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
all:           ## sim + gui
	@scripts/run-all.sh
monitor:       ## live DDS rates
	@scripts/run-sim.sh monitor
stop:          ## stop everything
	@scripts/stop.sh
clean: stop
	@rm -rf pkg sim/model native vendor
	@echo "cleaned generated dirs (vendor/ too — rerun scripts/setup.sh)"
