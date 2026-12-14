* Fixed slow OVPhysX startup with ray casters and other frame views. A frame view now binds only the bodies it
  tracks. Previously it mapped into the scene-data publication, which named every body in every environment.
