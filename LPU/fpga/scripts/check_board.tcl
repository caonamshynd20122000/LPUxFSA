# check_board.tcl — check one ZCU102 (JTAG cable serial) on a remote hw_server and read its PSU target.
#   xsdb fpga/scripts/check_board.tcl [serial] [host] [port]
# defaults: serial 210308A65523, host 172.16.36.2, port 3121
set serial [expr {$argc > 0 ? [lindex $argv 0] : "210308A65523"}]
set host   [expr {$argc > 1 ? [lindex $argv 1] : "172.16.36.2"}]
set port   [expr {$argc > 2 ? [lindex $argv 2] : "3121"}]
connect -url tcp:$host:$port
puts "== target tren server $host:$port"
puts [targets]
set mine {}
foreach t [targets -target-properties] {
    if {[string first $serial $t] >= 0} { lappend mine $t }
}
if {[llength $mine] == 0} { puts "KHONG THAY board $serial"; exit 1 }
puts "== board $serial: [llength $mine] target"
set psu ""
foreach t $mine {
    puts "  [dict get $t target_id] [dict get $t name]"
    if {[dict get $t name] eq "PSU"} { set psu [dict get $t target_id] }
}
if {$psu eq ""} { puts "KHONG THAY PSU"; exit 1 }
targets $psu
catch {puts "  CSU IDCODE    : [mrd -force -value 0xFFCA0040]"}
catch {puts "  BOOT_MODE_USER: [mrd -force -value 0xFF5E0200]"}
puts "OK board $serial"
