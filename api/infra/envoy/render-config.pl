#!/usr/bin/perl
# Render agent-gateway.yaml for Envoy: replace each ${XCELSIOR_*} with that
# environment variable, so the gateway's shared secret is never committed.
#
#   perl render-config.pl < agent-gateway.yaml > /tmp/envoy.yaml
#
# Perl, not envsubst: the envoyproxy/envoy image ships perl, sed and awk but not
# envsubst, and never did, so the gateway's old `envsubst` entrypoint could not
# start. An unset or empty variable is refused rather than rendered as "".
use strict;
use warnings;

while (my $line = <STDIN>) {
    $line =~ s{\$\{(XCELSIOR_[A-Z0-9_]+)\}}{
        (defined $ENV{$1} && length $ENV{$1})
            ? $ENV{$1}
            : die "render-config.pl: $1 is not set\n"
    }ge;
    print $line;
}
