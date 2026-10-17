.PHONY: setup setup-native sim gui native all run web monitor stop clean preflight publish backup record telemetry test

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
backup:        ## image a physical robot's eMMC   (ROBOT=user@host)
	@scripts/backup-robot.sh $(ROBOT)
record:        ## record a physical robot's DDS bus (ROBOT=user@host SECS=45)
	@scripts/record-robot.sh $(ROBOT) $(or $(SECS),45)
telemetry:     ## telemetry window only
	@scripts/run-native.sh telemetry
test:          ## end-to-end tests: headless sim + Unitree SDK clients over DDS
	@scripts/test.sh
monitor:       ## live DDS rates
	@scripts/run-sim.sh monitor
preflight:     ## check nothing private is tracked before publishing
	@scripts/preflight.sh
publish:       ## create the github repo and push (private by default)
	@scripts/publish.sh
stop:          ## stop everything
	@scripts/stop.sh
clean: stop
	@rm -rf pkg sim/model native vendor
	@echo "cleaned generated dirs (vendor/ too — rerun scripts/setup.sh)"
