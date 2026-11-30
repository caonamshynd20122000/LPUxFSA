set _mt [expr {[info exists ::env(MAX_THREADS)] && $::env(MAX_THREADS) ne "" ? $::env(MAX_THREADS) : 8}]
set_param general.maxThreads $_mt
puts "INFO: general.maxThreads set to [get_param general.maxThreads]"
