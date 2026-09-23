FROM ros:humble-ros-base
# RViz's Ogre renderer cannot create a GL window over XQuartz indirect GLX
# ("Unable to create the rendering window after 100 tries"), so run it against a
# virtual X server with llvmpipe software GL and serve the desktop over noVNC.
RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-humble-rviz2 ros-humble-rmw-cyclonedds-cpp \
      ros-humble-tf2-ros ros-humble-tf2-tools \
      xvfb x11vnc novnc websockify fluxbox \
      libgl1-mesa-dri libgl1-mesa-glx mesa-utils \
 && rm -rf /var/lib/apt/lists/*
ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
ENV LIBGL_ALWAYS_SOFTWARE=1
ENV GALLIUM_DRIVER=llvmpipe
ENV QT_X11_NO_MITSHM=1
ENV DISPLAY=:99
COPY start.sh /start.sh
RUN chmod +x /start.sh
EXPOSE 6080
CMD ["/start.sh"]
