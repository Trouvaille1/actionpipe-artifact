"""ActionPipe: cross-request pipelining for autoregressive VLA inference.

Every supported model has a module with a function enable_actionpipe(), which replaces the entry point of the model for
action generation: openvla, vla0, minivla, and jacobi for the Jacobi decoding of CEED-VLA.
"""
